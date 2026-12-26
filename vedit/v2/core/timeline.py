import hashlib
import math
from bisect import bisect_left, bisect_right, insort
from collections import Counter
from collections.abc import Iterator
from fractions import Fraction
from functools import cached_property
from itertools import pairwise

import msgspec

from . import ops as edit_ops
from .index import Interval, fraction, kept
from .ops import CUT_ID, FIELDS, duck_buses, duration, fades, join_targets, options, source_name, span_pin, split_range, versioned
from .ops import WordTiming as WordTiming
from .ops import seconds as seconds
from .schema import CutItem, Finding, Op, ProjectDoc, Refused, SourceTrack, parse_pin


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


class SourceShots:
    def __init__(self, shots: list[tuple[int, Shot]], fps: float):
        self.first_order = shots[0][0]
        self.rows = sorted((shot.start_s - shot.speed / fps, order, shot) for order, shot in shots)
        self.starts: list[float] = []
        self.latest_end: list[float] = []
        latest = -math.inf
        for start, _, shot in self.rows:
            self.starts.append(start)
            latest = max(latest, shot.source_at(shot.end_frame + 1, fps))
            self.latest_end.append(latest)

    def locate(self, point: float, fps: float, end: bool) -> tuple[int, int] | None:
        """Allow one frame of slack in the search, then round exactly in playback space."""
        first = bisect_left(self.latest_end, point)
        stop = bisect_right(self.starts, point)
        best = None
        for i in range(first, stop):
            _, order, shot = self.rows[i]
            if best is not None and order >= best[0]:
                continue
            frame = shot.start_frame + round((point - shot.start_s) * fps / shot.speed)
            if shot.start_frame <= frame < shot.end_frame or (end and frame == shot.end_frame):
                best = order, frame
                if order == self.first_order:
                    break
        return best


class CompiledTimeline(msgspec.Struct, frozen=True, dict=True):
    doc: ProjectDoc
    shots: tuple[Shot, ...]
    findings: tuple[Finding, ...]
    pins: tuple[tuple[Op, int, int], ...]
    voice_only: bool = False
    system_only: bool = False

    @property
    def frames(self) -> int:
        return self.shots[-1].end_frame if self.shots else 0

    @property
    def fps(self) -> float:
        return self.doc.canvas.fps

    # Lookups are derived from frozen fields, so they never go stale. `replace` starts a fresh cache.
    # The first of any duplicate ids wins, as in a scan.
    @cached_property
    def shot_by_id(self) -> dict[str, Shot]:
        return {s.id: s for s in reversed(self.shots)}

    @cached_property
    def camera_layouts(self) -> dict[int, list[tuple[float, float, str]]]:
        """Shot-relative segments for camera fingerprints, keyed by playback start to distinguish repeated IDs."""
        layouts: dict[int, list[tuple[float, float, str]]] = {}
        for shot, a, b, ops in segments(self, 0, self.frames):
            start = shot.start_frame
            layouts.setdefault(start, []).append((a - start, b - start, active_layout(self, ops)))
        return layouts

    @cached_property
    def transition_joins(self) -> dict[str, tuple[Shot, Shot] | None]:
        playable: dict[str, tuple[Shot, Shot]] = {}
        for left, right in pairwise(self.shots):
            playable.setdefault(f"{left.id}:{right.id}", (left, right))
        joins: dict[str, tuple[Shot, Shot] | None] = {}
        for label, pair in join_targets(self.doc):
            joins[label] = joins[pair] = playable.get(pair)
        return joins

    @cached_property
    def shots_by_source(self) -> dict[str, SourceShots]:
        groups: dict[str, list[tuple[int, Shot]]] = {}
        for order, shot in enumerate(self.shots):
            groups.setdefault(shot.source, []).append((order, shot))
        return {source: SourceShots(rows, self.fps) for source, rows in groups.items()}

    @cached_property
    def cut_by_id(self) -> dict[str, CutItem]:
        return {c.id: c for c in reversed(self.doc.cuts)}

    @cached_property
    def speech_index(self) -> dict[str, list[int]]:
        """Positions in `findings` of broken joins by "join", and of muted words by "cut:"."""
        rows: dict[str, list[int]] = {}
        for i, f in enumerate(self.findings):
            if f.code == "BROKEN_THOUGHT":
                rows.setdefault(f.at, []).append(i)
            elif f.code == "MUTED_SPEECH":
                # Addresses are "cut:track", but branch cuts and split tracks contain colons too. File under every prefix.
                for end, c in enumerate(f.at, 1):
                    if c == ":":
                        rows.setdefault(f.at[:end], []).append(i)
        return rows

    @cached_property
    def companions_by_group(self) -> dict[str, list[SourceTrack]]:
        groups: dict[str, list[SourceTrack]] = {}
        for track in self.doc.sources.values():
            if track.group and track.role != "screen":
                groups.setdefault(track.group, []).append(track)
        return groups

    def overlapping_shots(self, start: int, end: int) -> Iterator[Shot]:
        """Yield shots in program order that intersect [start, end)."""
        if start >= end:
            return
        first = bisect_right(self.shots, start, key=lambda shot: shot.end_frame)
        for i in range(first, len(self.shots)):
            shot = self.shots[i]
            if shot.start_frame >= end:
                break
            yield shot

    def tracks(self, shot: Shot) -> list[SourceTrack]:
        src = self.doc.sources[shot.source]
        cut = self.cut_by_id[shot.id]
        dialogue = self.doc.sources.get("dialogue")
        clean = dialogue is not None and cut.dialogue_offset_s is not None
        tracks = [src]
        if src.group:
            tracks.extend(
                s
                for s in self.companions_by_group.get(src.group, ())
                if s.id != src.id and not (clean and s.role in ("microphone", "dialogue"))
            )
        if dialogue and cut.dialogue_offset_s is not None:
            tracks.append(msgspec.structs.replace(dialogue, offset_s=dialogue.offset_s + cut.dialogue_offset_s))
        return tracks


def resolve(
    t: CompiledTimeline, pin: str, words: dict[str, list[WordTiming]], end: bool = False, *, lines: edit_ops.LineIndex | None = None
) -> int:
    if hit := t.shot_by_id.get(pin):
        return hit.end_frame if end else hit.start_frame
    kind = parse_pin(pin).kind
    if kind in ("time", "frame"):
        return round(seconds(pin, "", words, t.fps) * t.fps)
    if kind == "range":
        return resolve(t, split_range(pin)[int(end)], words, end, lines=lines)
    if pin.startswith("screen@"):
        screens = [s.id for s in t.doc.sources.values() if s.role == "screen"]
        if len(screens) != 1:
            raise Refused("Ambiguous screen", "ve show status")
        pin = screens[0] + pin[6:]
    sources = t.shots_by_source.keys() if kind == "line" or pin.startswith("screen@") else (source_name(pin),)
    best = None
    for source in sources:
        index = t.shots_by_source.get(source)
        if index is None:
            continue
        if best is not None and index.first_order >= best[0]:
            break
        src = t.doc.sources[source]
        try:
            point = seconds(pin, source, words, src.fps_num / src.fps_den or t.fps, end, lines=lines)
        except (IndexError, KeyError):
            continue
        hit_frame = index.locate(point, t.fps, end)
        if hit_frame is not None and (best is None or hit_frame < best):
            best = hit_frame
    if best is not None:
        return best[1]
    raise Refused(f"Unresolved {pin}", "ve show cuts")


def _owned_range(t: CompiledTimeline, pin: str, owner: str) -> tuple[int, int]:
    shot = t.shot_by_id.get(owner)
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


def beat_status(t: CompiledTimeline, words: dict[str, list[WordTiming]], *, lines: edit_ops.LineIndex | None = None) -> dict[str, bool]:
    if lines is None:
        lines = {}
    result: dict[str, bool] = {}
    intervals: dict[str, list[Interval]] = {}
    for beat in t.doc.beats:
        if interval := beat_interval(t, beat.target, words):
            src, a, b = interval
            if src not in intervals:
                intervals[src] = kept(t, src)
            result[beat.id] = b >= a and fraction(intervals[src], a, b) >= 0.5 - 1e-9
        else:
            try:
                result[beat.id] = 0 <= resolve(t, beat.target, words, lines=lines) < t.frames
            except (ValueError, KeyError, IndexError):
                result[beat.id] = False
    return result


def screen_plate(op: Op) -> bool:
    return op.name == "place" and options(op.args).get("depth") == "screen"


def segments(t: CompiledTimeline, start: float, stop: float) -> Iterator[tuple[Shot, float, float, list[Op]]]:
    for shot, left, right, indices in segment_pin_indices(t, start, stop):
        yield shot, left, right, [t.pins[i][0] for i in indices]


def segment_pin_indices(t: CompiledTimeline, start: float, stop: float) -> Iterator[tuple[Shot, float, float, list[int]]]:
    """Keep original pin positions so the renderer can recover timing and layer order even for duplicate operations."""
    pins = t.pins
    entering: list[int] = []
    boundaries: set[int] = set()
    for i, (op, lo, hi) in enumerate(pins):
        if lo < stop and hi > start:
            entering.append(i)
            if op.name in ("layout", "cam", "zoom") or screen_plate(op):
                boundaries.update((lo, hi))
    edges = sorted(boundaries)
    entering.sort(key=lambda i: pins[i][1])
    entered = 0
    active: list[int] = []
    for shot in t.shots:
        a, b = max(start, shot.start_frame), min(stop, shot.end_frame)
        if a >= b:
            continue
        for left, right in pairwise([a, *edges[bisect_right(edges, a) : bisect_left(edges, b)], b]):
            while entered < len(entering) and pins[entering[entered]][1] <= left:
                insort(active, entering[entered])
                entered += 1
            active = [i for i in active if left < pins[i][2]]
            yield shot, left, right, active.copy()


def transition_bounds(t: CompiledTimeline, op: Op) -> tuple[int, int, int]:
    """Outer bounds and the boundary between outgoing and incoming frames."""
    target, kind = op.args[:2]
    seconds = min(duration(options(op.args).get("dur", "0.4s")), 2 * t.frames / t.fps)
    if kind == "dip":
        if target not in t.transition_joins:
            raise Refused("Expected adjacent cuts for dip", "ve show cuts")
        if join := t.transition_joins[target]:
            left, right = join
            half = max(1, round(seconds * t.fps / 2))
            mid = left.end_frame
            return max(left.start_frame, mid - half), mid, min(right.end_frame, mid + half)
    elif shot := t.shot_by_id.get(target):
        length = max(1, round(seconds * t.fps))
        a, b = shot.start_frame, shot.end_frame
        return (a, a, min(b, a + length)) if kind == "fade-in" else (max(a, b - length), b, b)
    raise ValueError("Unresolved transition")


def camera(t: CompiledTimeline, shot: Shot) -> SourceTrack | None:
    return next((s for s in t.tracks(shot) if s.role == "camera" and s.width > 0 and s.height > 0), None)


def active_layout(t: CompiledTimeline, active: list[Op]) -> str:
    return next((op.args[1] for op in reversed(active) if op.name in ("layout", "cam")), str(t.doc.over.get("layout", "screen")))


def camera_findings(t: CompiledTimeline) -> Iterator[Finding]:
    live: set[str] = set()
    visible: dict[str, str] = {}
    framing: dict[str, tuple[str, ...]] = {}
    previous: dict[str, Op] = {}
    screens = {s.id for s in t.shots}
    missing: dict[str, str] = {}
    cams = {s.id: camera(t, s) for s in t.shots}
    for s in t.shots:
        cam = cams[s.id]
        if cam and s.start_s >= cam.offset_s - 0.05 and s.end_s <= cam.offset_s + cam.duration_s + 0.05:
            live.add(s.id)
    for s, a, b, active in segments(t, 0, t.frames):
        layout = active_layout(t, active)
        if layout == "screen":
            for op in reversed(active):
                if op.name in ("layout", "cam") and op.args[1] != "screen":
                    if s.id not in previous or previous[s.id].framing_order < op.framing_order:
                        previous[s.id] = op
                    break
        else:
            screens.discard(s.id)
        if layout in ("camera", "full", "split") or layout.startswith("inset"):
            visible.setdefault(s.id, layout)
            winner = next((op for op in reversed(active) if op.name in ("layout", "cam")), None)
            if winner:
                framing.setdefault(s.id, winner.args[1:])
            cam = cams[s.id]
            if not cam or s.source_at(a, t.fps) < cam.offset_s - 0.05 or s.source_at(b, t.fps) > cam.offset_s + cam.duration_s + 0.05:
                missing.setdefault(s.id, layout)
    counts = Counter(layout for key, layout in visible.items() if key in live)
    majority = bool(counts) and sum(counts.values()) * 5 >= len(live) * 3
    dominant = counts.most_common(1)[0][0] if counts else "camera"
    common = Counter(args for key, args in framing.items() if key in live and args[0] == dominant)
    fallback = common.most_common(1)[0][0] if common else (dominant,)
    for i, s in enumerate(t.shots):
        key = s.id
        if key in missing:
            msg = f"{key} uses {missing[key]} but camera track is missing or ended"
            fix = "screen"
        elif (
            key in live
            and key in screens
            and (majority or (0 < i < len(t.shots) - 1 and t.shots[i - 1].id in visible and t.shots[i + 1].id in visible))
        ):
            msg = f"{key} switches to screen-only while camera is available"
            neighbors = t.shots[max(0, i - 1) : i + 2]
            args = previous[key].args[1:] if key in previous else next((framing[n.id] for n in neighbors if n.id in framing), fallback)
            # A neighbor's temporal range must not extend the repair into other shots.
            fix = " ".join(arg for arg in args if not arg.startswith(("to=", "dur=")))
        else:
            continue
        yield Finding("CAM_DROPPED", "advisory", key, msg, f've do "layout {key} {fix}" or ve do "accept CAM_DROPPED {key}"')


def compile_timeline(
    doc: ProjectDoc, words: dict[str, list[WordTiming]], version: str | None = None, *, new_pins: frozenset[str] = frozenset()
) -> CompiledTimeline:
    doc = versioned(doc, version)
    lines: edit_ops.LineIndex = {}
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
            first, last = (
                round(seconds(p, src.id, words, float(native), i == 1, lines=lines) * native) for i, p in enumerate((cut.start, cut.end))
            )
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
        has_voice, has_system = False in buses, True in buses
        for duck in doc.tracks.audio_fx:
            if duck.name == "duck" and (not has_voice or not any(duck_buses(duck, has_system, bool(doc.tracks.music)))):
                findings.append(
                    Finding("DUCK_NOOP", "advisory", duck.id, "Duck needs voice and a matching system or music track", "ve show status")
                )
    for field in sorted(set(FIELDS.values())):
        ops: tuple[Op, ...] = getattr(doc.tracks, field)
        for op in ops:
            if op.name == "transition":
                try:
                    lo, _, hi = transition_bounds(t, op)
                    pins.append((op, lo, hi))
                except ValueError:
                    findings.append(Finding("PIN_DRIFT", "hard", op.id, "Unresolved transition", f've do "remove {op.id}"'))
                continue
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
            shot = t.shot_by_id.get(target)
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
                    lo = resolve(t, target, words, lines=lines)
                    if span_pin(target):
                        hi = resolve(t, target, words, True, lines=lines)
                    elif op.name == "audio-fx" and "ramp" in opts:
                        hi = min(at, lo + max(1, math.ceil(min(duration(opts["ramp"]), at / t.fps) * t.fps)))
                    else:
                        hi = (
                            at
                            if op.name in ("layout", "audio-fx", "duck")
                            else min(at, lo + round((2.5 if op.name == "hook" else 2) * t.fps))
                        )
                if "to" in opts:
                    hi = resolve(t, opts["to"], words, True, lines=lines)
                if "dur" in opts:
                    hi = min(at, lo + round(min(duration(opts["dur"]), at / t.fps) * t.fps))
                if not 0 <= lo < hi <= at:
                    raise ValueError
                if op.name == "place" and sum(fades(opts)) > (hi - lo) / t.fps + 1e-9:
                    raise Refused("Fades exceed plate duration", "Shorten fade= or extend the plate")
                if op.name in ("music", "sfx") and sum(fades(opts)) > (hi - lo) / t.fps + 1e-9:
                    raise Refused("Fades exceed track duration", "Shorten fade= or extend the track")
            except ValueError as exc:
                if op.name in ("music", "sfx", "place") and op.id not in new_pins:
                    reason = str(exc) or "Invalid track span"
                    findings.append(Finding("PIN_DRIFT", "hard", op.id, reason, f've do "remove {op.id}"'))
                    continue
                if "to" in opts or op.name in ("music", "sfx", "place"):
                    if isinstance(exc, Refused):
                        raise
                    raise Refused("Invalid track span", "ve show cuts") from exc
                findings.append(Finding("PIN_DRIFT", "hard", target, "Unresolved track target", "ve show tracks"))
                continue
            if op.name == "layout" and "zoom" in opts:
                cameras = (src for s in t.overlapping_shots(lo, hi) for src in t.tracks(s) if src.role == "camera")
                if any(src.width and src.height and min(src.width, src.height) < 2 * float(opts["zoom"]) for src in cameras):
                    raise Refused("Webcam crop smaller than two pixels", "Reduce layout zoom")
            if op.name == "place" and cut_edges:
                gaps: list[str] = []
                for edge_name, frame in (("start", lo), ("end", hi)):
                    if frame in cut_edges or cut_edges.isdisjoint(range(frame - 3, frame + 4)):
                        continue
                    near = min(cut_edges, key=lambda e: abs(e - frame))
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
    from .audio import planned_audio
    from .flow import SpeechFingerprints, finding_fingerprint, flow_findings

    # Older projects have no cross-lane order. Stable ties retain their original precedence.
    pins.sort(key=lambda pin: pin[0].framing_order)
    t = msgspec.structs.replace(t, pins=tuple(pins))
    from .review import section_span

    for sec in doc.sections:
        if any(section_span(t, token, words) is None for token in sec.spans):
            findings.append(Finding("SECTION_DRIFT", "advisory", sec.name, "Section span no longer resolves", "ve show sections"))
    findings.extend(camera_findings(t))
    plans = planned_audio(t) if words else ()  # Speech findings, the only users, need a transcript.
    findings.extend(flow_findings(t, words, plans))
    retained = beat_status(t, words, lines=lines)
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

    # Acceptances saved before fingerprints existed match by position alone.
    by_place = {(a.code, a.at) for a in doc.accepted if not a.fingerprint}
    by_print = {(a.code, a.fingerprint) for a in doc.accepted if a.fingerprint}
    printed = {code for code, _ in by_print}

    speech = SpeechFingerprints(t, plans)

    def accepted(f: Finding) -> bool:
        return (f.code, f.at) in by_place or (f.code in printed and (f.code, finding_fingerprint(t, f, speech)) in by_print)

    return msgspec.structs.replace(t, findings=tuple(f for f in findings if f.sev == "hard" or not accepted(f)))


def audio_window(shot: Shot, src: SourceTrack, fps: float, left: float, right: float) -> tuple[float, float, float]:
    origin = shot.start_frame / fps + (src.offset_s - shot.start_s) / shot.speed
    begin = max(left, origin)
    return begin, min(right, origin + src.duration_s / shot.speed), (begin - origin) * shot.speed


def audio_sources(t: CompiledTimeline, shot: Shot) -> list[SourceTrack]:
    tracks = t.tracks(shot)
    separate = [s for s in tracks if s.role in ("microphone", "system", "audio", "dialogue") and s.audio]
    if t.doc.over.get("paired_audio"):
        # Raw paired recordings carry voice in the webcam and system sound in the screen.
        # Explicit stems replace their respective embedded streams. Keep handoff routing intact.
        cam = camera(t, shot)
        if cam and cam.audio and not any(s.role != "system" for s in separate):
            separate.append(msgspec.structs.replace(cam, role="microphone"))
        screen = tracks[0]
        if (cam or separate) and screen.role == "screen" and screen.audio and not any(s.role == "system" for s in separate):
            separate.append(msgspec.structs.replace(screen, role="system"))
    selected = separate or [s for s in tracks if s.audio][:1]
    # Filter after routing so omitting a stem never reactivates an embedded fallback.
    if t.system_only:
        return [s for s in selected if s.role == "system"]
    return [s for s in selected if s.role != "system"] if t.voice_only else selected


def source_mix(t: CompiledTimeline, track: str) -> CompiledTimeline:
    """Edited source sound before ducking, music and SFX. Preserve the take routing."""
    if track not in ("microphone", "system", "all"):
        raise Refused("Expected microphone, system or all", "ve listen --help")
    return msgspec.structs.replace(
        t,
        pins=tuple(pin for pin in t.pins if pin[0].name in ("audio-fx", "mute")),
        voice_only=track == "microphone",
        system_only=track == "system",
    )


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
