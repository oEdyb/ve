import hashlib
from fractions import Fraction

import msgspec

from .ops import FIELDS, options, split_range, versioned
from .schema import Finding, Op, ProjectDoc, Refused, SourceTrack, parse_pin


class WordTiming(msgspec.Struct, frozen=True):
    start_s: float
    end_s: float
    text: str = ""
    line: int = 1


class Shot(msgspec.Struct, frozen=True):
    id: str
    source: str
    start_frame: int
    end_frame: int
    start_s: float
    end_s: float
    speed: float
    audio_start_s: float
    audio_end_s: float

    def source_at(self, frame: float, fps: float) -> float:
        return self.start_s + (frame - self.start_frame) * self.speed / fps


class CompiledTimeline(msgspec.Struct, frozen=True):
    doc: ProjectDoc
    shots: tuple[Shot, ...]
    findings: tuple[Finding, ...]
    pins: tuple[tuple[Op, int, int], ...]

    @property
    def frames(self) -> int:
        return self.shots[-1].end_frame if self.shots else 0

    @property
    def fps(self) -> float:
        return self.doc.canvas.fps

    def tracks(self, shot: Shot) -> list[SourceTrack]:
        src = self.doc.sources[shot.source]
        cut = next(c for c in self.doc.cuts if c.id == shot.id)
        dialogue = self.doc.sources.get("dialogue")
        clean = dialogue is not None and cut.dialogue_offset_s is not None
        tracks = [src] + [
            s
            for s in self.doc.sources.values()
            if src.group
            and s.group == src.group
            and s.id != src.id
            and s.role != "screen"
            and not (clean and s.role in ("microphone", "dialogue"))
        ]
        if dialogue and cut.dialogue_offset_s is not None:
            tracks.append(msgspec.structs.replace(dialogue, offset_s=dialogue.offset_s + cut.dialogue_offset_s))
        return tracks


def seconds(pin: str, source: str, words: dict[str, list[WordTiming]], fps: float, end: bool = False) -> float:
    kind = parse_pin(pin).kind
    if kind == "frame":
        return int(pin[1:]) / fps
    if kind == "time":
        return float(pin[:-1])
    if kind == "source":
        name, t = pin.split("@")
        if name not in (source, "screen"):
            raise KeyError(name)
        return seconds(t, source, words, fps, end)
    if kind == "range":
        return seconds(split_range(pin)[int(end)], source, words, fps, end)
    if kind == "line":
        line = [w for w in words[source] if w.line == int(pin[1:])]
        return line[-1].end_s if end else line[0].start_s
    name, num = pin.rstrip("<>").split(".")
    if name != source:
        raise KeyError(name)
    w = words[name][int(num)]
    return w.end_s if pin.endswith(">") or (end and not pin.endswith("<")) else w.start_s


def resolve(t: CompiledTimeline, pin: str, words: dict[str, list[WordTiming]], end: bool = False) -> int:
    if parse_pin(pin).kind in ("time", "frame"):
        return round(seconds(pin, "", words, t.fps) * t.fps)
    if parse_pin(pin).kind == "range":
        return resolve(t, split_range(pin)[int(end)], words, end)
    if pin.startswith("screen@"):
        screens = [s.id for s in t.doc.sources.values() if s.role == "screen"]
        if len(screens) != 1:
            raise Refused("Ambiguous screen", "ve show status")
        pin = screens[0] + pin[6:]
    for shot in t.shots:
        src = t.doc.sources[shot.source]
        try:
            s = seconds(pin, shot.source, words, src.fps_num / src.fps_den or t.fps, end)
        except (IndexError, KeyError):
            continue
        f = shot.start_frame + round((s - shot.start_s) * t.fps / shot.speed)
        if shot.start_frame <= f < shot.end_frame or (end and f == shot.end_frame):
            return f
    raise Refused(f"Unresolved {pin}", "ve show cuts")


def compile_timeline(doc: ProjectDoc, words: dict[str, list[WordTiming]], version: str | None = None) -> CompiledTimeline:
    doc = versioned(doc, version)
    shots: list[Shot] = []
    findings: list[Finding] = []
    pins: list[tuple[Op, int, int]] = []
    rate = Fraction(doc.canvas.fps_num, doc.canvas.fps_den)
    at = 0
    for cut in doc.cuts:
        src = doc.sources.get(cut.source)
        if not src:
            findings.append(Finding("MISSING_SOURCE", "hard", cut.id, cut.source, "ve show status"))
            continue
        try:
            native = Fraction(src.fps_num, src.fps_den) or rate
            first, last = (round(seconds(p, src.id, words, float(native), i == 1) * native) for i, p in enumerate((cut.start, cut.end)))
            a, b = float(first / native), float(last / native)
            n = round((last - first) * rate / native / Fraction(str(cut.speed)))
            if n <= 0 or a < src.offset_s - 0.00001 or b > src.duration_s + src.offset_s + 0.5 / float(rate):
                raise IndexError
        except (ValueError, KeyError, IndexError):
            findings.append(Finding("PIN_DRIFT", "hard", cut.id, "Invalid cut boundaries", "ve show cuts"))
            continue
        shots.append(
            Shot(
                cut.id,
                src.id,
                at,
                at + n,
                a,
                b,
                cut.speed,
                max(0, at / float(rate) - cut.audio_lead_s),
                (at + n) / float(rate) + cut.audio_trail_s,
            )
        )
        if n / rate < Fraction(3, 5):
            findings.append(Finding("SHORT_SHOT", "advisory", cut.id, "Under 0.6s", "ve show cuts", f"ve look at f{at}"))
        at += n
    if not shots:
        findings.append(Finding("EMPTY_TIMELINE", "hard", "", "No playable cuts", "ve show schema"))
    shots = [msgspec.structs.replace(s, audio_end_s=min(s.audio_end_s, at / float(rate))) for s in shots]
    for i in range(len(shots) - 1):
        prev, nxt = shots[i], shots[i + 1]
        has_trail = prev.audio_end_s > prev.end_frame / float(rate) + 1e-6
        has_lead = nxt.audio_start_s < nxt.start_frame / float(rate) - 1e-6
        if has_trail and has_lead:
            findings.append(
                Finding(
                    "JL_CONFLICT",
                    "hard",
                    nxt.id,
                    f"{prev.id} trail and {nxt.id} lead both cross join",
                    f've do "pace {nxt.id} lead=0"',
                )
            )
        elif has_lead:
            shots[i] = msgspec.structs.replace(prev, audio_end_s=min(prev.audio_end_s, nxt.audio_start_s))
        elif has_trail:
            shots[i + 1] = msgspec.structs.replace(nxt, audio_start_s=max(nxt.audio_start_s, prev.audio_end_s))
    t = CompiledTimeline(doc, tuple(shots), (), ())
    for field in sorted(set(FIELDS.values())):
        ops: tuple[Op, ...] = getattr(doc.tracks, field)
        for op in ops:
            if op.name == "place":
                asset = doc.assets.get(op.args[1])
                if (asset.path if asset else op.args[1]).lower().endswith((".html", ".htm")):
                    findings.append(Finding("HTML_UNRASTERIZED", "hard", op.id, "Rasterize HTML first", "ve run html --help"))
            target = op.args[0]
            shot = next((s for s in shots if s.id == target), None)
            try:
                if shot:
                    lo, hi = shot.start_frame, shot.end_frame
                else:
                    lo = resolve(t, target, words)
                    if parse_pin(target).kind in ("range", "word", "line") and not target.endswith(("<", ">")):
                        hi = resolve(t, target, words, True)
                    else:
                        hi = at if op.name in ("layout", "audio-fx") else min(at, lo + round((2.5 if op.name == "hook" else 2) * t.fps))
                opts = options(op.args)
                if "to" in opts:
                    hi = resolve(t, opts["to"], words, True)
                if "dur" in opts:
                    hi = min(at, lo + round(float(opts["dur"][:-1]) * t.fps))
                if not 0 <= lo < hi <= at:
                    raise ValueError
                pins.append((op, lo, hi))
            except ValueError:
                findings.append(Finding("PIN_DRIFT", "hard", target, "Unresolved track target", "ve show tracks"))
    return CompiledTimeline(
        doc,
        t.shots,
        tuple(f for f in findings if f.sev == "hard" or not any((a.code, a.at) == (f.code, f.at) for a in doc.accepted)),
        tuple(pins),
    )


def audio_window(shot: Shot, src: SourceTrack, fps: float, left: float, right: float) -> tuple[float, float, float]:
    origin = shot.start_frame / fps + (src.offset_s - shot.start_s) / shot.speed
    begin = max(left, origin)
    return begin, min(right, origin + src.duration_s / shot.speed), (begin - origin) * shot.speed


def audio_sources(t: CompiledTimeline, shot: Shot) -> list[SourceTrack]:
    tracks = t.tracks(shot)
    separate = [s for s in tracks if s.role in ("microphone", "system", "audio", "dialogue") and s.audio]
    return separate or [s for s in tracks if s.audio][:1]


def span_fingerprint(t: CompiledTimeline, lo: int, hi: int) -> str:
    rows = [
        (
            s.source,
            t.doc.sources[s.source].sha256,
            s.start_frame,
            s.end_frame,
            round(s.start_s, 6),
            round(s.end_s, 6),
            round(s.speed, 6),
        )
        for s in t.shots
        if s.end_frame > lo and s.start_frame < hi
    ]
    return hashlib.sha256(msgspec.json.encode(rows)).hexdigest()[:16]
