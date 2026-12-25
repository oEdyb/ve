"""Plan absolute 48 kHz envelopes before selecting a preview range."""

from fractions import Fraction

import msgspec

from .ops import duration, matches_track, options, track
from .schema import Op, SourceTrack
from .timeline import CompiledTimeline, Shot, audio_sources

RATE = 48000
SYSTEM_BLEND_S = 0.5


def sample_at(frame: float, fps_num: int, fps_den: int) -> int:
    return round(Fraction(frame) * RATE * fps_den / fps_num)


class SystemBlend(msgspec.Struct, frozen=True):
    join: int
    half: int


class AudioSpan(msgspec.Struct, frozen=True):
    shot: Shot
    src: SourceTrack
    origin: int
    start: int
    end: int
    fade_in: int
    fade_out: int
    incoming: SystemBlend | None = None
    outgoing: SystemBlend | None = None

    @property
    def envelope(self) -> tuple[int, int]:
        lo = self.incoming.join - self.incoming.half if self.incoming else self.start
        hi = self.outgoing.join + self.outgoing.half if self.outgoing else self.end
        return lo, hi

    def window(self, first: int, last: int) -> tuple[int, int, int, int] | None:
        """Full envelope bounds and visible bounds, all on the same sample clock."""
        lo, hi = self.envelope
        left, right = max(first, lo), min(last, hi)
        return (lo, hi, left, right) if left < right else None

    @property
    def duration(self) -> int:
        return self.end - self.start


def audio_plan(t: CompiledTimeline) -> tuple[AudioSpan, ...]:
    c = t.doc.canvas
    spans: list[AudioSpan] = []
    previous: list[int] = []
    for shot in t.shots:
        current: list[int] = []
        anchor = sample_at(shot.start_frame, c.fps_num, c.fps_den)
        for src in audio_sources(t, shot):
            origin = anchor + round((src.offset_s - shot.start_s) * RATE / shot.speed)
            start = max(origin, round(shot.audio_start_s * RATE))
            end = min(origin + round(src.duration_s * RATE / shot.speed), round(shot.audio_end_s * RATE))
            if end <= start:
                continue
            fade = min(RATE // 100, (end - start) // 4)
            if src.role == "system":
                current.append(len(spans))
            spans.append(AudioSpan(shot, src, origin, start, end, fade, fade))
        for i, j in zip(previous, current, strict=False):
            a, b = spans[i], spans[j]
            if a.end != b.start:
                continue
            delta = (a.shot.end_s - a.src.offset_s) - (b.shot.start_s - b.src.offset_s)
            continuous = a.src.media == b.src.media and a.shot.speed == b.shot.speed and abs(delta) < 0.01
            post = a.origin + round(a.src.duration_s * RATE / a.shot.speed) - a.end
            half = min(round(SYSTEM_BLEND_S * RATE) // 2, a.duration // 8, b.duration // 8, post, b.start - b.origin)
            if continuous:
                spans[i] = msgspec.structs.replace(a, fade_out=0)
                spans[j] = msgspec.structs.replace(b, fade_in=0)
            elif half:
                blend = SystemBlend(a.end, half)
                spans[i] = msgspec.structs.replace(a, outgoing=blend, fade_out=2 * half)
                spans[j] = msgspec.structs.replace(b, incoming=blend, fade_in=2 * half)
        previous = current
    return tuple(spans)


class AppliedEffect(msgspec.Struct, frozen=True):
    op: Op
    start: int
    end: int
    soft: int = 0


class PlannedAudio(msgspec.Struct, frozen=True):
    span: AudioSpan
    effects: tuple[AppliedEffect, ...] = ()


def source_time_at(span: AudioSpan, sample: int) -> float:
    return span.src.offset_s + (sample - span.origin) * span.shot.speed / RATE


def sample_for_source(span: AudioSpan, source_s: float) -> int:
    return span.origin + round((source_s - span.src.offset_s) * RATE / span.shot.speed)


class PinnedEffect(msgspec.Struct, frozen=True):
    op: Op
    start: int
    end: int
    opts: dict[str, str]
    target: str
    whole: bool
    owner: str


def reaching(spans: tuple[AudioSpan, ...], pins: list[PinnedEffect]) -> list[list[PinnedEffect]]:
    """The effects that can touch each span, in pin order. Owned effects only reach their own cut."""
    owned: dict[str, list[int]] = {}
    free: list[int] = []
    for i, pin in enumerate(pins):
        (owned.setdefault(pin.owner, []) if pin.owner else free).append(i)
    free.sort(key=lambda i: pins[i].start)
    result: list[list[PinnedEffect]] = [[] for _ in spans]
    live: list[int] = []
    entered = 0
    # Lead, trail and blends reorder envelopes, so sweep by envelope start instead of span order.
    for n in sorted(range(len(spans)), key=lambda n: spans[n].envelope[0]):
        lo, hi = spans[n].envelope
        while entered < len(free) and pins[free[entered]].start < hi:
            live.append(free[entered])
            entered += 1
        live = [i for i in live if pins[i].end > lo]
        result[n] = [pins[i] for i in sorted([*live, *owned.get(spans[n].shot.id, ())])]
    return result


def planned_audio(t: CompiledTimeline) -> tuple[PlannedAudio, ...]:
    c = t.doc.canvas

    def sample(frame: int) -> int:
        return sample_at(frame, c.fps_num, c.fps_den)

    pins: list[PinnedEffect] = []
    for op, a, b in t.pins:
        if op.name in ("mute", "audio-fx"):
            opts = options(op.args)
            whole = op.args[0] in t.shot_by_id and not opts.keys() & {"dur", "to"}
            owner = op.args[0] if whole else ""
            if op.name == "mute":
                owner = opts.get("cut", owner)
            pins.append(PinnedEffect(op, sample(a), sample(b), opts, track(op), whole, owner))
    spans = audio_plan(t)
    plans: list[PlannedAudio] = []
    for span, near in zip(spans, reaching(spans, pins), strict=True):
        shot = span.shot
        lo, hi = span.envelope
        active: list[AppliedEffect] = []
        for pin in near:
            op, a, b, opts = pin.op, pin.start, pin.end, pin.opts
            if not matches_track(span.src, pin.target):
                continue
            soft = 0
            if op.name == "mute":
                soft = min(hi - lo, round(duration(opts.get("soft", "12ms"), zero=True) * RATE))
                if pin.owner and b >= sample(shot.end_frame):
                    b = hi
            # Ramps retain their picture anchor even across audio handles.
            if pin.whole and "ramp" not in opts:
                a, b = lo, hi
            if a < hi and b > lo:
                active.append(AppliedEffect(op, a, b, soft))
        plans.append(PlannedAudio(span, tuple(active)))
    return tuple(plans)
