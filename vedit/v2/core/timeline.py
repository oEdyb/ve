import hashlib
import math
from collections.abc import Iterator
from fractions import Fraction

import msgspec

from .index import fraction, kept
from .ops import CUT_ID, FIELDS, duration, fades, options, source_name, span_pin, split_range, versioned
from .ops import WordTiming as WordTiming
from .ops import seconds as seconds
from .schema import Finding, Op, ProjectDoc, Refused, SourceTrack, parse_pin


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


def resolve(t: CompiledTimeline, pin: str, words: dict[str, list[WordTiming]], end: bool = False) -> int:
    for shot in t.shots:
        if shot.id == pin:
            return shot.end_frame if end else shot.start_frame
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


def _owned_range(t: CompiledTimeline, pin: str, owner: str) -> tuple[int, int]:
    shot = next((s for s in t.shots if s.id == owner), None)
    if shot is None:
        raise ValueError
    src = t.doc.sources[shot.source]
    rate = Fraction(t.doc.canvas.fps_num, t.doc.canvas.fps_den)
    native = Fraction(src.fps_num, src.fps_den) or rate

    def frame(edge: str) -> int:
        try:
            delta = round(seconds(edge, src.id, {}, float(native)) * native) - round(shot.start_s * native)
        except KeyError as exc:
            raise ValueError from exc
        pos = shot.start_frame + round(delta * rate / native / Fraction(str(shot.speed)))
        return max(shot.start_frame, min(pos, shot.end_frame))

    a, b = split_range(pin)
    return frame(a), frame(b)


def beat_interval(t: CompiledTimeline, target: str, words: dict[str, list[WordTiming]]) -> tuple[str, float, float] | None:
    try:
        first, last = split_range(target) if parse_pin(target).kind == "range" else (target, target)
        src = source_name(first)
        track = t.doc.sources[src]
        fps = track.fps_num / track.fps_den or t.fps
        a = seconds(first, src, words, fps)
        b = seconds(last, src, words, fps, True) if first != last else a
        return src, a, b
    except (ValueError, KeyError, IndexError):
        return None


def beat_status(t: CompiledTimeline, words: dict[str, list[WordTiming]]) -> dict[str, bool]:
    result: dict[str, bool] = {}
    for beat in t.doc.beats:
        if interval := beat_interval(t, beat.target, words):
            src, a, b = interval
            result[beat.id] = b >= a and fraction(kept(t, src), a, b) >= 0.5 - 1e-9
        else:
            try:
                result[beat.id] = 0 <= resolve(t, beat.target, words) < t.frames
            except (ValueError, KeyError, IndexError):
                result[beat.id] = False
    return result


def screen_plate(op: Op) -> bool:
    return op.name == "place" and options(op.args).get("depth") == "screen"


def segments(t: CompiledTimeline, start: float, stop: float) -> Iterator[tuple[Shot, float, float, list[Op]]]:
    for shot in t.shots:
        a, b = max(start, shot.start_frame), min(stop, shot.end_frame)
        if a >= b:
            continue
        marks = sorted(
            {a, b, *(f for op, lo, hi in t.pins if op.name in ("layout", "cam", "zoom") or screen_plate(op) for f in (lo, hi) if a < f < b)}
        )
        for left, right in zip(marks, marks[1:], strict=False):
            yield shot, left, right, [op for op, lo, hi in t.pins if lo <= left < hi]


def covers_camera(t: CompiledTimeline, lo: int, hi: int) -> bool:
    for shot, a, b, active in segments(t, lo, hi):
        layout = next((x.args[1] for x in reversed(active) if x.name in ("layout", "cam")), str(t.doc.over.get("layout")))
        if layout.startswith("inset") and any(
            src.role == "camera"
            and src.width > 0
            and src.height > 0
            and shot.source_at(a, t.fps) < src.offset_s + src.duration_s
            and shot.source_at(b, t.fps) > src.offset_s
            for src in t.tracks(shot)
        ):
            return True
    return False


def compile_timeline(
    doc: ProjectDoc, words: dict[str, list[WordTiming]], version: str | None = None, *, new_audio: frozenset[str] = frozenset()
) -> CompiledTimeline:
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
    for shot in shots:
        if round(shot.audio_end_s * 48000) <= round(shot.audio_start_s * 48000):
            raise Refused(f"{shot.id}: empty audio window", "Check lead and trail on adjacent cuts")
    t = CompiledTimeline(doc, tuple(shots), (), ())
    cut_edges = {s.start_frame for s in shots} | {s.end_frame for s in shots}
    if any(op.name == "duck" for op in doc.tracks.audio_fx):
        buses = {src.role == "system" for shot in shots for src in audio_sources(t, shot)}
        if len(buses) < 2:
            for duck in doc.tracks.audio_fx:
                if duck.name == "duck":
                    findings.append(
                        Finding("DUCK_NOOP", "advisory", duck.id, "Duck has no system or voice track to process", "ve show status")
                    )
    for field in sorted(set(FIELDS.values())):
        ops: tuple[Op, ...] = getattr(doc.tracks, field)
        for op in ops:
            if op.name == "place":
                asset = doc.assets.get(op.args[1])
                if (asset.path if asset else op.args[1]).lower().endswith((".png", ".jpg", ".jpeg", ".webp")) and duration(
                    options(op.args).get("cue", "0s"), zero=True
                ):
                    raise Refused("cue= requires a video plate", "Remove cue= on still images")
                if (asset.path if asset else op.args[1]).lower().endswith((".html", ".htm")):
                    findings.append(Finding("HTML_UNRASTERIZED", "hard", op.id, "Rasterize HTML first", "ve run html --help"))
            opts = options(op.args)
            target = op.args[0]
            shot = next((s for s in shots if s.id == target), None)
            if op.name == "mute" and not shot and not opts.keys() & {"dur", "to"} and not CUT_ID.fullmatch(target) and not span_pin(target):
                raise Refused("Mute needs a span, dur= or to=", "ve show schema")
            try:
                if shot:
                    lo, hi = shot.start_frame, shot.end_frame
                elif op.name == "mute" and "cut" in opts:
                    lo, hi = _owned_range(t, target, opts["cut"])
                    if lo == hi and not opts.keys() & {"dur", "to"}:
                        continue
                else:
                    lo = resolve(t, target, words)
                    if span_pin(target):
                        hi = resolve(t, target, words, True)
                    elif op.name == "audio-fx" and "ramp" in opts:
                        hi = min(at, lo + max(1, math.ceil(min(duration(opts["ramp"]), at / t.fps) * t.fps)))
                    else:
                        hi = (
                            at
                            if op.name in ("layout", "audio-fx", "duck")
                            else min(at, lo + round((2.5 if op.name == "hook" else 2) * t.fps))
                        )
                if "to" in opts:
                    hi = resolve(t, opts["to"], words, True)
                if "dur" in opts:
                    hi = min(at, lo + round(min(duration(opts["dur"]), at / t.fps) * t.fps))
                if not 0 <= lo < hi <= at:
                    raise ValueError
                if op.name in ("music", "sfx") and sum(fades(opts)) > (hi - lo) / t.fps + 1e-9:
                    raise Refused("Fades exceed track duration", "Shorten fade= or extend the track")
            except ValueError as exc:
                if op.name in ("music", "sfx") and op.id not in new_audio:
                    reason = str(exc) or "Invalid track span"
                    findings.append(Finding("PIN_DRIFT", "hard", op.id, reason, f've do "remove {op.id}"'))
                    continue
                if "to" in opts or op.name in ("music", "sfx"):
                    if isinstance(exc, Refused):
                        raise
                    raise Refused("Invalid track span", "ve show cuts") from exc
                findings.append(Finding("PIN_DRIFT", "hard", target, "Unresolved track target", "ve show tracks"))
                continue
            if op.name == "layout" and "zoom" in opts:
                cameras = (src for s in shots if s.start_frame < hi and s.end_frame > lo for src in t.tracks(s) if src.role == "camera")
                if any(src.width and src.height and min(src.width, src.height) < 2 * float(opts["zoom"]) for src in cameras):
                    raise Refused("Webcam crop smaller than two pixels", "Reduce layout zoom")
            if op.name == "place" and cut_edges:
                gaps: list[str] = []
                for edge_name, frame in (("start", lo), ("end", hi)):
                    if frame in cut_edges:
                        continue
                    near = min(cut_edges, key=lambda e: abs(e - frame))
                    if 0 < abs(frame - near) <= 3:
                        gaps.append(f"{edge_name} f{frame} is {frame - near:+d}f from cut f{near}")
                if gaps:
                    findings.append(
                        Finding(
                            "PLATE_GAP",
                            "advisory",
                            op.id,
                            f"Plate {', '.join(gaps)} (possible flash)",
                            f'Align {op.id} with cut boundary or ve do "accept PLATE_GAP {op.id}"',
                        )
                    )
            pins.append((op, lo, hi))
    from .flow import finding_fingerprint, flow_findings

    t = msgspec.structs.replace(t, pins=tuple(pins))
    for op, lo, hi in pins:
        if op.name == "place" and options(op.args).get("depth", "front") == "front" and covers_camera(t, lo, hi):
            findings.append(
                Finding(
                    "CAM_COVERED",
                    "advisory",
                    op.id,
                    "Foreground plate covers active webcam inset",
                    f'Use depth=screen on {op.id} or ve do "accept CAM_COVERED {op.id}"',
                )
            )
    findings.extend(flow_findings(t, words))
    retained = beat_status(t, words)
    for beat in doc.beats:
        if not retained[beat.id]:
            findings.append(
                Finding(
                    "BEAT_LOST",
                    "advisory",
                    beat.id,
                    f"Beat '{beat.note}' ({beat.target}) missing from timeline",
                    f've do "keep {beat.target}"',
                )
            )
    for beat in doc.beats:
        if retained[beat.id] and beat.after and not retained.get(beat.after):
            findings.append(
                Finding("PAYOFF_WITHOUT_SETUP", "advisory", beat.id, f"Beat '{beat.note}' kept without setup {beat.after}", "ve show beats")
            )

    def accepted(f: Finding) -> bool:
        return any(
            (a.code, a.at) == (f.code, f.at) and (not a.fingerprint or a.fingerprint == finding_fingerprint(t, f)) for a in doc.accepted
        )

    return msgspec.structs.replace(t, findings=tuple(f for f in findings if f.sev == "hard" or not accepted(f)))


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
