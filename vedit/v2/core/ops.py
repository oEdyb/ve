import math
import re
import shlex
from collections.abc import Callable, Iterator, Sequence
from fractions import Fraction
from functools import cached_property
from itertools import groupby, pairwise
from typing import TYPE_CHECKING

import msgspec
from msgspec.structs import replace

from .schema import (
    RANGE,
    AcceptedFinding,
    Beat,
    CutItem,
    Finding,
    Op,
    ProjectDoc,
    Refused,
    ReviewSpan,
    Section,
    SourceTrack,
    Tracks,
    VersionPatch,
    parse_pin,
    transition,
)

if TYPE_CHECKING:
    from .flow import SpeechFingerprints
    from .timeline import CompiledTimeline

LAYOUTS = ("screen", "camera", "full", "split", "inset", "inset-br", "inset-bl", "inset-tr", "inset-tl")
FIELDS = {
    "transition": "transitions",
    "place": "overlays",
    "layout": "layouts",
    "zoom": "zooms",
    "cam": "cam_modes",
    "text": "texts",
    "hook": "texts",
    "sfx": "sfx",
    "music": "music",
    "audio-fx": "audio_fx",
    "mute": "audio_fx",
    "duck": "audio_fx",
}
PREFIX = {
    "transitions": "trn",
    "overlays": "ov",
    "layouts": "l",
    "zooms": "z",
    "cam_modes": "cam",
    "texts": "t",
    "sfx": "sfx",
    "music": "music",
    "audio_fx": "afx",
}
ARITY = {
    "index": (2, 2),
    "section": (1, 10000),
    "beat": (2, 4),
    "words": (2, 2),
    "keep": (1, 2),
    "skip": (3, 3),
    "air": (2, 2),
    "mute": (1, 1),
    "duck": (1, 1),
    "drop": (1, 1),
    "edge": (3, 3),
    "pace": (1, 1),
    "move": (2, 2),
    "remove": (1, 1),
    "accept": (2, 2),
    "version": (1, 1),
    "promote": (1, 1),
    "merge": (1, 50),
}
CUT_ID = re.compile(r"(?:[\w-]+:)?k\d+")
PAIR = re.compile(rf"({CUT_ID.pattern}):({CUT_ID.pattern})")
HELP = "ve show schema"
BRANCH_FIX = 'Run promote or merge as its own command on main, e.g. ve do "promote NAME"'
OP_USAGE: dict[str, str] = {
    "keep": "keep START END [before=CUT | after=CUT]",
    "skip": "skip CUT LAST_KEPT NEXT_KEPT",
    "drop": "drop CUT",
    "edge": "edge CUT start|end SOURCE_PIN",
    "pace": "pace CUT speed=RATE [lead=DURATION] [trail=DURATION]",
    "move": "move CUT INDEX",
    "air": "air CUT DURATION [soft=12ms]",
    "mute": "mute PIN_OR_SPAN [dur=DURATION | to=PIN] [track=microphone|system|all] [soft=12ms]",
    "audio-fx": "audio-fx PIN gain=XdB [track=all|microphone|system] [ramp=DURATION] [dur=DURATION | to=PIN]",
    "duck": "duck PIN_OR_SPAN [track=all|system|music] [depth=-10dB] [release=350ms] [threshold=XdB] [attack=30ms] [dur=DURATION | to=PIN]",
    "music": "music PIN FILE [dur=DURATION | to=PIN] [cue=DURATION] [fade=IN[,OUT]] [gain=XdB]",
    "sfx": "sfx PIN FILE [dur=DURATION | to=PIN] [cue=DURATION] [fade=IN[,OUT]] [gain=XdB]",
    "text": "text PIN TEXT [dur=DURATION]",
    "hook": "hook [PIN] TEXT [dur=DURATION]",
    "place": "place PIN FILE [dur=DURATION] [depth=screen|front|behind]",
    "layout": "layout PIN NAME [dur=DURATION]",
    "zoom": "zoom PIN FACTOR [fx=0.5 fy=0.5] [dur=DURATION]",
    "cam": "cam PIN MODE [dur=DURATION]",
    "transition": "transition jN dip or transition kN fade-in|fade-out [dur=0.4s]",
    "section": "section NAME SPAN [promise=TEXT] [raw=SOURCE_RANGE]",
    "beat": "beat SOURCE_RANGE TEXT [role=ROLE] [after=ID]",
    "index": "index SOURCE FILE",
    "words": "words SOURCE FILE",
    "version": "version NAME",
    "promote": "promote NAME",
    "merge": "merge NAME [NAME ...]",
    "remove": "remove ID",
    "accept": "accept CODE ID",
}


def join_targets(doc: ProjectDoc) -> Iterator[tuple[str, str]]:
    for i, (left, right) in enumerate(pairwise(doc.cuts), 1):
        yield f"j{i}", f"{left.id}:{right.id}"


def join_target(doc: ProjectDoc, target: str) -> str:
    for label, pair in join_targets(doc):
        if target in (label, pair):
            return pair
    raise Refused("Expected adjacent cuts for dip", "ve show cuts")


def transition_color(op: Op) -> str:
    color = options(op.args).get("color", "black")
    if not re.fullmatch(r"black|white|(?:#|0x)[0-9a-fA-F]{6}", color):
        raise Refused("Invalid transition color", "Use black, white or #RRGGBB")
    return color


def source_name(pin: str) -> str:
    kind = parse_pin(pin).kind
    if kind == "source":
        return pin.split("@")[0]
    if kind == "word":
        return pin.split(".")[0]
    raise Refused("Source time requires a source prefix", 'use e.g. ve do "keep s0@0s s0@4s"')


def op_label(args: tuple[str, ...]) -> str:
    flags = set(options(args))
    rest = [a for a in args[1:] if a.split("=", 1)[0] not in flags]
    return " ".join(rest)[:48]


def options(args: tuple[str, ...]) -> dict[str, str]:
    return dict(
        a.split("=", 1)
        for a in args
        if a.startswith(
            (
                "color=",
                "cue=",
                "cut=",
                "fade=",
                "dur=",
                "to=",
                "lead=",
                "trail=",
                "speed=",
                "fx=",
                "fy=",
                "follow=",
                "ease=",
                "depth=",
                "matte=",
                "zoom=",
                "mirror=",
                "soft=",
                "track=",
                "attack=",
                "release=",
                "threshold=",
                "ramp=",
                "layer=",
            )
        )
        or a.startswith("gain=")
    )


def text_content(op: Op) -> str:
    return " ".join(x for x in op.args[1:] if not x.startswith(("dur=", "to=", "depth=", "matte=")))


def focus(op: Op) -> tuple[float, float]:
    opts = options(op.args)
    return float(opts.get("fx", "0.5")), float(opts.get("fy", "0.5"))


def zoom_follow(op: Op) -> str:
    return options(op.args).get("follow", "")


def zoom_ease(op: Op) -> str:
    return options(op.args).get("ease", "snappy")


def duration(value: str, *, zero: bool = False) -> float:
    if not re.fullmatch(r"(?:[0-9]+(?:[.][0-9]+)?|[.][0-9]+)m?s", value):
        raise Refused("Expected duration in s or ms", HELP)
    n = float(value.removesuffix("s").removesuffix("m")) / (1000 if value.endswith("ms") else 1)
    if not math.isfinite(n) or (not zero and n == 0):
        raise Refused("Invalid duration", HELP)
    return n


def span_pin(pin: str) -> bool:
    kind = parse_pin(pin).kind
    return kind in ("range", "line") or (kind == "word" and not pin.endswith(("<", ">")))


def duck_target(op: Op) -> str:
    return options(op.args).get("track", "auto")


def duck_buses(op: Op, has_system: bool, has_music: bool) -> tuple[bool, bool]:
    target = duck_target(op)
    return (
        has_system and target in ("auto", "system", "all"),
        has_music and (target in ("music", "all") or (target == "auto" and not has_system)),
    )


def track(op: Op) -> str:
    if op.name == "duck":
        return duck_target(op)
    return options(op.args).get("track", "microphone" if op.name == "mute" else "all")


def effect_slot(op: Op, pin: str | None = None) -> tuple[str, str, str]:
    """Automatic leveling must not replace a manual gain at the same pin."""
    lane = "match-voice" if op.name == "audio-fx" and "layer=match" in op.args else op.name
    return lane, pin or op.args[0], track(op)


def matches_track(src: SourceTrack, target: str) -> bool:
    return target == "all" or target == ("system" if src.role == "system" else "microphone")


def gain_db(op: Op) -> float:
    return float(op.args[1][5:].removesuffix("dB"))


def fades(opts: dict[str, str]) -> tuple[float, float]:
    values = opts.get("fade", "0s").split(",")
    if len(values) > 2 or any(parse_pin(x).kind != "time" or not math.isfinite(float(x[:-1])) for x in values):
        raise Refused("Invalid fade", HELP)
    return float(values[0][:-1]), float(values[-1][:-1])


def parse_op(line: str) -> Op:
    try:
        parts = shlex.split(line)
    except ValueError as e:
        raise Refused(str(e), HELP) from e
    if not parts or parts[0] not in FIELDS | ARITY:
        raise Refused(f"Unknown operation {line}", HELP)
    name, *args = parts
    flags = ("speed=", "lead=", "trail=") if name in ("keep", "pace", "edge") else ("dur=", "to=") if name in FIELDS else ()
    if name in ("air", "mute"):
        flags += ("soft=",)
    if name in ("mute", "audio-fx", "duck"):
        flags += ("track=",)
    if name == "mute":
        flags += ("cut=",)
    if name == "audio-fx":
        flags += ("ramp=", "layer=")
    if name == "duck":
        flags += ("attack=", "release=", "threshold=", "depth=")
    if name == "keep":
        flags += ("after=", "before=")
    if name in ("music", "sfx"):
        flags += ("gain=", "cue=", "fade=")
    if name == "zoom":
        flags += ("fx=", "fy=", "follow=", "ease=")
    if name in ("text", "place", "hook"):
        flags += ("depth=", "matte=")
    if name == "layout":
        flags += ("zoom=", "fx=", "fy=", "mirror=")
    if name == "place":
        flags += ("cue=", "fade=")
    if name == "transition":
        flags = ("dur=", "color=")
    if name in ("hook", "text") and any(x.startswith("cue=") for x in args):
        raise Refused("cue= requires a video plate", HELP)
    params = [x for x in args if x.startswith(flags)]
    args = [x for x in args if not x.startswith(flags)]
    opts = options(tuple(params))
    if name == "keep":
        for x in params:
            if x.startswith(("after=", "before=")):
                side, anchor = x.split("=", 1)
                opts[side] = anchor
        if "after" in opts and "before" in opts:
            raise Refused("Choose either before= or after=", HELP)
    if name == "keep" and len(args) == 3:
        source_name(args[1])
        if args[0] == source_name(args[1]):
            args = args[1:]
    if name == "hook" and args:
        try:
            parse_pin(args[0])
        except Refused:
            if not CUT_ID.fullmatch(args[0]):
                args.insert(0, "0s")
    lo, hi = ARITY.get(name, (2, 100 if name in ("text", "hook") else 2))
    if not lo <= len(args) <= hi or len(opts) != len(params) or ("dur" in opts and "to" in opts) or (name == "pace" and not params):
        unknown = [x for x in args if re.match(r"[\w-]+=", x) and not (name == "audio-fx" and x.startswith("gain="))]
        detail = f": unknown option {', '.join(unknown)}" if unknown else ""
        fix = OP_USAGE.get(name, HELP)
        if name == "music" and any(x.startswith("duck=") for x in unknown):
            fix += "; use a separate duck op: duck 0s track=music depth=-10dB"
        raise Refused(f"Wrong arguments for {name}{detail}", fix)
    if name == "layout":
        if args[1] not in LAYOUTS:
            raise Refused(f"Unknown layout {args[1]}", HELP)
        if args[1] in ("screen", "split") and opts.keys() & {"zoom", "fx", "fy", "mirror"}:
            raise Refused("Camera framing requires camera, full or inset", HELP)
    if name == "transition":
        target, kind = args
        if kind == "dip":
            if not (re.fullmatch(r"j[1-9]\d*", target) or PAIR.fullmatch(target)):
                raise Refused("Dip requires a join", "Use transition jN dip or transition kN fade-in / fade-out")
        elif kind in ("fade-in", "fade-out"):
            if not CUT_ID.fullmatch(target) or PAIR.fullmatch(target):
                raise Refused("Fade requires one cut", "Use transition kN fade-in / fade-out or transition jN dip")
        else:
            raise Refused("Unknown transition", "Use dip, fade-in or fade-out")
        duration(opts.get("dur", "0.4s"))
        item = Op(name, tuple(args + params))
        transition_color(item)
        return item
    if name in FIELDS and not CUT_ID.fullmatch(args[0]):
        parse_pin(args[0])
        if name == "mute" and not opts.keys() & {"dur", "to"} and not span_pin(args[0]):
            raise Refused("Mute needs a span, dur= or to=", HELP)
    if (
        name == "mute"
        and "cut" in opts
        and (
            not CUT_ID.fullmatch(opts["cut"])
            or opts.keys() & {"dur", "to"}
            or not all(parse_pin(pin).kind == "source" for pin in split_range(args[0]))
        )
    ):
        raise Refused("Expected source range and cut ID", HELP)
    if name == "air":
        duration(args[1])
    if name == "keep":
        if len(args) == 1:
            if parse_pin(args[0]).kind != "range":
                source_name(args[0])
                raise Refused("Expected range", HELP)
            args = list(split_range(args[0]))
            # Accept the source ranges returned by show unused, e.g. c0@2s-4s.
            if parse_pin(args[0]).kind == "source" and parse_pin(args[1]).kind in ("time", "frame"):
                args[1] = f"{source_name(args[0])}@{args[1]}"
        if source_name(args[0]) != source_name(args[1]):
            raise Refused("Mixed source clocks", HELP)
    if name == "skip":
        source_name(args[1])
        source_name(args[2])
    if name == "edge":
        source_name(args[2])
    if name in ("version", "promote", "merge") and not all(re.fullmatch(r"[\w-]+", arg) for arg in args):
        raise Refused("Invalid version", HELP)
    if name == "duck" and "track" in opts and opts["track"] not in ("system", "music", "all"):
        raise Refused(f"Invalid duck track: {opts['track']}", OP_USAGE[name])
    try:
        for k, v in opts.items():
            if k in ("before", "after", "cut"):
                continue
            if k in ("soft", "attack", "release", "ramp") or (k == "dur" and name in ("audio-fx", "mute", "duck")):
                duration(v, zero=k == "soft")
                continue
            if k == "track":
                if name != "duck" and v not in ("microphone", "system", "all"):
                    raise ValueError
                continue
            if name == "duck" and k in ("depth", "threshold"):
                db = float(v.removesuffix("dB"))
                if not math.isfinite(db) or db > 0 or (k == "depth" and db == 0):
                    raise ValueError
                continue
            if k == "cue" and name == "place":
                duration(v, zero=True)
                continue
            if k in ("depth", "matte"):
                if not v or (k == "depth" and v not in ("front", "behind") and not (name == "place" and v == "screen")):
                    raise ValueError
                continue
            if k == "mirror":
                if v not in ("on", "off"):
                    raise ValueError
                continue
            if k == "zoom":
                if not math.isfinite(float(v)) or float(v) < 1:
                    raise ValueError
                continue
            if k == "follow":
                if v != "cursor" or "fx" in opts or "fy" in opts:
                    raise ValueError
                continue
            if k == "ease":
                if v not in ("smooth", "snappy", "linear", "instant"):
                    raise ValueError
                continue
            if k in ("fx", "fy"):
                if not 0 <= float(v) <= 1:
                    raise ValueError
                continue
            if k == "to":
                if not CUT_ID.fullmatch(v):
                    parse_pin(v)
                continue
            if k == "fade":
                fades(opts)
                continue
            if k == "layer":
                if v != "match" or opts.keys() & {"dur", "to", "ramp"} or not CUT_ID.fullmatch(args[0]):
                    raise ValueError
                continue
            if k == "gain":
                if not math.isfinite(float(v.removesuffix("dB"))):
                    raise ValueError
                continue
            if k in ("cue", "dur") and parse_pin(v).kind != "time":
                raise ValueError
            n = float(v.removesuffix("s"))
            if not math.isfinite(n) or n < 0 or (not n and k in ("speed", "dur")):
                raise ValueError
        if name in ("zoom", "audio-fx"):
            value = float(args[1] if name == "zoom" else args[1].removeprefix("gain=").removesuffix("dB"))
            if name == "audio-fx" and not math.isfinite(10 ** (value / 20)):
                raise ValueError
            if not math.isfinite(value) or (name == "zoom" and value < 1) or (name == "audio-fx" and not args[1].startswith("gain=")):
                raise ValueError
    except (ValueError, OverflowError) as e:
        raise Refused("Invalid effect or timing value", HELP) from e
    return Op(name, tuple(args + params))


def split_range(pin: str) -> tuple[str, str]:
    if m := RANGE.fullmatch(pin):
        return m[1], m[2]
    raise Refused("Invalid range", HELP)


class WordTiming(msgspec.Struct, frozen=True):
    start_s: float
    end_s: float
    text: str = ""
    line: int = 1


LineIndex = dict[str, dict[int, tuple[float, float]]]


def seconds(
    pin: str, source: str, words: dict[str, list[WordTiming]], fps: float, end: bool = False, *, lines: LineIndex | None = None
) -> float:
    kind = parse_pin(pin).kind
    if kind == "frame":
        return int(pin[1:]) / fps
    if kind == "time":
        return float(pin[:-1])
    if kind == "source":
        name, t = pin.split("@")
        if name not in (source, "screen"):
            raise KeyError(name)
        return seconds(t, source, words, fps, end, lines=lines)
    if kind == "range":
        return seconds(split_range(pin)[int(end)], source, words, fps, end, lines=lines)
    if kind == "line":
        number = int(pin[1:])
        if lines is None:
            rows = reversed(words[source]) if end else iter(words[source])
            for word in rows:
                if word.line == number:
                    return word.end_s if end else word.start_s
            raise IndexError
        if source not in lines:
            bounds: dict[int, tuple[float, float]] = {}
            for word in words[source]:
                start = bounds[word.line][0] if word.line in bounds else word.start_s
                bounds[word.line] = start, word.end_s
            lines[source] = bounds
        return lines[source][number][int(end)]
    name, num = pin.rstrip("<>").split(".")
    if name != source:
        raise KeyError(name)
    w = words[name][int(num)]
    return w.end_s if pin.endswith(">") or (end and not pin.endswith("<")) else w.start_s


CUT_RANGE = re.compile(f"({CUT_ID.pattern})-({CUT_ID.pattern})")
ROLES = {"screen", "camera", "microphone", "system", "dialogue"}


def parse_section(args: tuple[str, ...]) -> Section:
    name, *rest = args
    if not re.fullmatch(r"[\w-]+", name):
        raise Refused("Invalid section name", HELP)
    spans: list[str] = []
    raw: list[ReviewSpan] = []
    meta: dict[str, str] = {}
    for token in rest:
        key, sep, value = token.partition("=")
        if key == "raw" and sep:
            m = re.fullmatch(r"([\w.-]+)@(\d+(?:\.\d+)?)s-(\d+(?:\.\d+)?)s(?::([\w,]+))?", value)
            if not m or not float(m[2]) < float(m[3]) < math.inf:
                raise Refused("Invalid raw interval", HELP)
            roles = tuple(m[4].split(",")) if m[4] else ()
            if set(roles) - ROLES:
                raise Refused("Invalid track role", HELP)
            raw.append(ReviewSpan(m[1], float(m[2]), float(m[3]), roles))
        elif sep and key in ("title", "promise") and key not in meta:
            meta[key] = value
        elif (
            CUT_ID.fullmatch(token) or CUT_RANGE.fullmatch(token) or re.fullmatch(r"(?:f\d+|\d+(?:\.\d+)?s)-(?:f\d+|\d+(?:\.\d+)?s)", token)
        ):
            spans.append(token)
        else:
            raise Refused("Invalid section span or option", HELP)
    return Section(name, meta.get("title", ""), tuple(spans), tuple(raw), meta.get("promise", ""))


def parse_beat(op: Op, bid: str) -> Beat:
    target, note, *rest = op.args
    parse_pin(target)
    opts = dict(x.split("=", 1) for x in rest if x.startswith(("role=", "after=")))
    if len(opts) != len(rest) or not note.strip() or ("after" in opts and not opts["after"]):
        raise Refused("Invalid beat", HELP)
    try:
        return msgspec.convert(dict(id=bid, target=target, note=note, by=op.by, **opts), type=Beat)
    except msgspec.ValidationError as e:
        raise Refused("Invalid beat role", HELP) from e


class Unaccepted:
    """A document's findings before acceptances hide any. Compiled on first use, then shared."""

    def __init__(self, doc: ProjectDoc, words: dict[str, list[WordTiming]] | None) -> None:
        self.doc = replace(doc, accepted=())
        self.words = words or {}

    @cached_property
    def timeline(self) -> "CompiledTimeline":
        from .timeline import compile_timeline

        return compile_timeline(self.doc, self.words)

    @cached_property
    def speech(self) -> "SpeechFingerprints":
        from .flow import SpeechFingerprints

        return SpeechFingerprints(self.timeline)

    def fingerprint(self, finding: Finding) -> str:
        from .flow import finding_fingerprint

        return finding_fingerprint(self.timeline, finding, self.speech)


def _timing(a: tuple[str, ...]) -> dict[str, float]:
    return {
        dict(speed="speed", lead="audio_lead_s", trail="audio_trail_s")[k]: float(v.removesuffix("s"))
        for k, v in options(a).items()
        if k in ("lead", "trail", "speed")
    }


def _keep_runs(ops: Sequence[Op]) -> Iterator[Op | list[Op]]:
    def append(op: Op) -> bool:
        return op.name == "keep" and not any(arg.startswith(("before=", "after=")) for arg in op.args[2:])

    for consecutive, group in groupby(ops, append):
        if not consecutive:
            yield from group
        else:
            run = list(group)
            yield run[0] if len(run) == 1 else run


def _keeps(doc: ProjectDoc, ops: Sequence[Op], ns: str, *, replaying: bool = False) -> tuple[ProjectDoc, list[Op]]:
    cuts = list(doc.cuts)
    prefix = ns + "k"
    num = doc.counters.get(prefix, 1) if ns else doc.next_id
    used: set[str] | None = None
    existing = ((c.source, c.start, c.end) for c in doc.cuts if c.id.startswith(ns))
    seen: set[tuple[str, str, str]] = set()

    def duplicate(span: tuple[str, str, str]) -> bool:
        if len(ops) == 1:
            return span in existing
        if span in seen:
            return True
        for prior in existing:
            seen.add(prior)
            if prior == span:
                return True
        seen.add(span)
        return False

    added: list[Op] = []
    for op in ops:
        a = op.args
        timing = _timing(a)
        source = source_name(a[0])
        if source not in doc.sources:
            raise Refused(f"Unknown source {source}", "ve show status")
        pos = len(cuts)
        for arg in a[2:]:
            if arg.startswith(("before=", "after=")):
                side, anchor = arg.split("=", 1)
                index = next((i for i, c in enumerate(cuts) if c.id == anchor), None)
                if index is None:
                    raise Refused(f"Unknown cut {anchor}", "ve show cuts")
                pos = index + int(side == "after")
        span = source, a[0], a[1]
        if not replaying and duplicate(span):
            continue
        if len(ops) == 1:
            while any(c.id == f"{prefix}{num}" for c in cuts):
                num += 1
        else:
            if used is None:
                used = {c.id for c in cuts}
            while f"{prefix}{num}" in used:
                num += 1
        cuts.insert(pos, replace(CutItem(f"{prefix}{num}", *span, by=op.by), **timing))
        added.append(op)
        num += 1
    if not added:
        return doc, added
    return replace(doc, cuts=tuple(cuts), next_id=doc.next_id if ns else num, counters={**doc.counters, prefix: num}), added


def _split(
    doc: ProjectDoc, cut: CutItem, a: tuple[str, ...], right_id: str, words: dict[str, list[WordTiming]] | None, allow_unresolved: bool
) -> tuple[CutItem, CutItem]:
    src = doc.sources[cut.source]
    fps = src.fps_num / src.fps_den or doc.canvas.fps
    if any(source_name(pin) != cut.source for pin in a[1:]):
        raise Refused("Wrong skip source", "ve show cuts")
    try:
        bounds = [
            round(seconds(pin, cut.source, words or {}, fps, end) * fps)
            for pin, end in ((cut.start, False), (a[1], True), (a[2], False), (cut.end, True))
        ]
        if not bounds[0] < bounds[1] < bounds[2] < bounds[3]:
            raise Refused("Skip must be strictly inside the cut", "ve show cuts")
    except (KeyError, IndexError) as exc:
        # Stored branch patches were validated at write time, before replay without transcripts.
        if words is not None or not allow_unresolved:
            raise Refused("Unresolved skip pin", "ve show words") from exc
    return replace(cut, end=a[1], audio_trail_s=0.0), replace(cut, id=right_id, start=a[2], audio_lead_s=0.0)


def _extend_sections(doc: ProjectDoc, ends: dict[str, str]) -> tuple[Section, ...]:
    def extend(span: str) -> str:
        if span in ends:
            return f"{span}-{ends[span]}"
        if (m := CUT_RANGE.fullmatch(span)) and m[2] in ends:
            return f"{m[1]}-{ends[m[2]]}"
        return span

    return tuple(replace(x, spans=tuple(map(extend, x.spans))) for x in doc.sections)


def _batch_skips(doc: ProjectDoc, ops: Sequence[Op], words: dict[str, list[WordTiming]] | None) -> ProjectDoc | None:
    """Split an unadorned main timeline in order, materializing cuts and sections once."""
    if len(ops) < 2 or not all(op.name == "skip" and len(op.args) == 3 for op in ops) or doc.tracks != Tracks():
        return None
    cuts = {c.id: c for c in doc.cuts}
    if len(cuts) != len(doc.cuts) or doc.next_id < 0:
        return None
    num = doc.next_id
    following: dict[str, str] = {}
    splits: list[tuple[str, str]] = []
    for op in ops:
        key = op.args[0]
        if not re.fullmatch(r"k\d+", key) or any("=" in arg for arg in op.args):
            return None
        if key not in cuts:
            raise Refused("Unknown cut", "ve show cuts")
        while f"k{num}" in cuts:
            num += 1
        right = f"k{num}"
        num += 1
        cut = cuts[key]
        cuts[key], cuts[right] = _split(doc, replace(cut, by=op.by or cut.by), op.args, right, words, False)
        if key in following:
            following[right] = following[key]
        following[key] = right
        splits.append((key, right))

    ordered: list[CutItem] = []
    for cut in doc.cuts:
        key = cut.id
        ordered.append(cuts[key])
        while key in following:
            key = following[key]
            ordered.append(cuts[key])
    # Only the first split moves an original endpoint. Follow later splits of its right half.
    ends: dict[str, str] = {}
    for key, right in reversed(splits):
        ends[key] = ends.get(right, right)
    return replace(doc, cuts=tuple(ordered), sections=_extend_sections(doc, ends), next_id=num, counters={**doc.counters, "k": num})


def _apply(
    doc: ProjectDoc,
    op: Op,
    ns: str,
    *,
    replaying: bool = False,
    words: dict[str, list[WordTiming]] | None = None,
    unaccepted: Unaccepted | None = None,
) -> ProjectDoc:
    name, a = op.name, op.args
    key = a[0]
    if name in ("merge", "promote"):
        raise Refused("Use a standalone branch operation", BRANCH_FIX)
    if name == "section":
        section = parse_section(a)
        if any(span.source not in doc.sources for span in section.sources):
            raise Refused("Unknown section source", "ve show status")
        sections = {x.name: x for x in doc.sections}
        sections[key] = section
        return replace(doc, sections=tuple(sections.values()))
    if name == "beat":
        prefix = ns + "b"
        num = doc.counters.get(prefix, 1)
        beat = parse_beat(op, f"{prefix}{num}")
        if beat.after and not any(b.id == beat.after for b in doc.beats):
            raise Refused("Unknown setup beat", "ve show beats")
        return replace(doc, beats=(*doc.beats, beat), counters={**doc.counters, prefix: num + 1})
    if name in ("words", "index"):
        if key not in doc.sources:
            raise Refused(f"Unknown source {key}", "ve show status")
        if name == "index":
            return replace(doc, sources={**doc.sources, key: replace(doc.sources[key], index_path=a[1])})
        return replace(doc, sources={**doc.sources, key: replace(doc.sources[key], words_path=a[1])})
    if name == "version":
        if key == "main":
            raise Refused("Reserved version name: main", "ve do --help")
        return replace(doc, versions={key: VersionPatch(), **doc.versions})
    if name == "accept":
        fp = op.id
        if not fp and (a[1].startswith("j") or key in ("MUTED_SPEECH", "CAM_DROPPED")):
            unaccepted = unaccepted or Unaccepted(doc, words)
            finding = next((f for f in unaccepted.timeline.findings if (f.code, f.at) == a), None)
            if finding:
                fp = unaccepted.fingerprint(finding)
        accepted = AcceptedFinding(key, a[1], fp)
        return replace(doc, accepted=tuple(dict.fromkeys((*doc.accepted, accepted))))
    if name == "remove":
        if any("section:" + x.name == key for x in doc.sections):
            return replace(doc, sections=tuple(x for x in doc.sections if "section:" + x.name != key))
        if any(b.id == key for b in doc.beats):
            return replace(doc, beats=tuple(b for b in doc.beats if b.id != key))
        for field in set(FIELDS.values()):
            entries: tuple[Op, ...] = getattr(doc.tracks, field)
            if any(i.id == key for i in entries):
                return replace(doc, tracks=replace(doc.tracks, **{field: tuple(i for i in entries if i.id != key)}))
        raise Refused("Unknown track item", "ve show tracks")
    if name in FIELDS:
        owner = options(a).get("cut") if name == "mute" else None
        if name == "transition" and a[1] == "dip":
            key = join_target(doc, key)
            a = (key, *a[1:])
            op = replace(op, args=a)
        elif (owner or CUT_ID.fullmatch(key)) and not any(c.id == (owner or key) for c in doc.cuts):
            raise Refused("Unknown cut", "ve show cuts")
        field = FIELDS[name]
        items: tuple[Op, ...] = getattr(doc.tracks, field)
        match = next((i for i in items if (i.name, i.args) == (name, a) and i.id.startswith(ns)), None)
        if match and not replaying and name not in ("cam", "layout", "transition"):
            return doc
        prefix = ns + PREFIX[field]
        num = doc.counters.get(prefix, 1)
        item_id = f"{prefix}{num}"
        if name in ("cam", "layout"):
            # These two lanes compete for the same framing decision.
            prior = (*doc.tracks.cam_modes, *doc.tracks.layouts)
            latest = max((o.framing_order for o in prior), default=0)
            if match:
                if match.framing_order == latest and latest and not replaying:
                    return doc
                item_id = match.id
                items = tuple(i for i in items if i != match)
            op = replace(op, framing_order=1 + latest)
        if name == "transition":
            same = tuple(i for i in items if i.args[:2] == a[:2])
            if match and len(same) == 1 and not replaying:
                return doc
            if same and same[0].id.startswith(ns):
                item_id = same[0].id
            items = tuple(i for i in items if i not in same)
        if name in ("audio-fx", "duck"):
            old = next((i for i in items if i.name == name and i.args[0] == key and effect_slot(i) == effect_slot(op)), None)
            if old and old.id.startswith(ns):
                item_id = old.id
            items = tuple(i for i in items if i != old)
        return replace(
            doc, counters={**doc.counters, prefix: num + 1}, tracks=replace(doc.tracks, **{field: (*items, replace(op, id=item_id))})
        )
    if name == "keep":
        return _keeps(doc, (op,), ns, replaying=replaying)[0]
    cuts = list(doc.cuts)
    timing = _timing(a)

    def next_cut_number() -> int:
        num = doc.counters.get(ns + "k", 1) if ns else doc.next_id
        while any(c.id == f"{ns}k{num}" for c in doc.cuts):
            num += 1
        return num

    index = next((i for i, c in enumerate(cuts) if c.id == key), None)
    if index is None:
        raise Refused("Unknown cut", "ve show cuts")
    cut = cuts.pop(index)
    cut = replace(cut, by=op.by or cut.by)

    def pin(t: float) -> str:
        return f"{cut.source}@" + f"{t:.6f}".rstrip("0").rstrip(".") + "s"

    if name == "air":
        src = doc.sources[cut.source]
        fps = src.fps_num / src.fps_den or doc.canvas.fps
        if ns and parse_pin(cut.end).kind in ("word", "line"):
            raise Refused("Air on an alternate version needs a source-time end", "Set the cut end with edge first")
        try:
            old_end = seconds(cut.end, cut.source, words or {}, fps, end=True)
        except (KeyError, IndexError) as exc:
            raise Refused("Unresolved air end", "ve show words") from exc
        new_end = old_end + duration(a[1]) * cut.speed
        limit = src.offset_s + src.duration_s
        rate = Fraction(doc.canvas.fps_num, doc.canvas.fps_den)
        native = Fraction(src.fps_num, src.fps_den) or rate
        new_end = round(new_end, 6)
        last = round(new_end * native)
        if float(last / native) > limit + 0.5 / float(rate):
            raise Refused(f"Air exceeds source end ({max(0, limit - old_end) / cut.speed:.3f}s available)", "Shorten air")

        end_pin = pin(new_end)
        if last <= round(old_end * native):
            raise Refused("Air adds no source frames", "Lengthen air")
        cuts.insert(index, replace(cut, end=end_pin))
        mute = Op("mute", (f"{pin(old_end)}-{end_pin}", f"cut={key}", *a[2:]), by=op.by)
        for old in doc.tracks.audio_fx:
            opts = options(old.args)
            if old.name != "mute" or opts.get("cut") != key or track(old) != track(mute):
                continue
            start, end = split_range(old.args[0])
            if seconds(end, cut.source, {}, fps) == round(old_end, 6) and duration(opts.get("soft", "12ms"), zero=True) == duration(
                options(a).get("soft", "12ms"), zero=True
            ):
                extended = replace(old, args=(f"{start}-{end_pin}", *old.args[1:]))
                items = tuple(i for i in doc.tracks.audio_fx if i != old)
                return replace(doc, cuts=tuple(cuts), tracks=replace(doc.tracks, audio_fx=(*items, extended)))
        return _apply(replace(doc, cuts=tuple(cuts)), mute, ns, replaying=True)

    def clipped(item: Op, segment: CutItem) -> Op | None:
        src = doc.sources[segment.source]
        rate = Fraction(doc.canvas.fps_num, doc.canvas.fps_den)
        native = Fraction(src.fps_num, src.fps_den) or rate
        fps = float(native)
        left, right_pin = split_range(item.args[0])
        seg_start: float | None = None
        try:
            begin = seconds(left, segment.source, {}, fps)
            finish = seconds(right_pin, segment.source, {}, fps)
            for is_end, boundary in enumerate((segment.start, segment.end)):
                if words is None and (ns or replaying) and parse_pin(boundary).kind in ("word", "line"):
                    # Transcript-free branch views still clamp to the compiled shot.
                    continue
                point = seconds(boundary, segment.source, words or {}, fps, bool(is_end))
                if not is_end:
                    seg_start = point
                if is_end and finish > point:
                    finish, right_pin = point, pin(point)
                elif not is_end and begin < point:
                    begin, left = point, pin(point)
        except (KeyError, IndexError) as exc:
            raise Refused("Unresolved mute boundary", "ve show words") from exc
        a_nat, b_nat = round(begin * native), round(finish * native)
        if a_nat >= b_nat:
            return None
        speed = Fraction(str(segment.speed))
        if seg_start is not None:
            origin = round(seg_start * native)
            if round((b_nat - origin) * rate / native / speed) <= round((a_nat - origin) * rate / native / speed):
                return None
        elif round((b_nat - a_nat) * rate / native / speed) <= 0:
            return None
        rest = tuple(f"cut={segment.id}" if x.startswith("cut=") else x for x in item.args[1:])
        return replace(item, args=(f"{left}-{right_pin}", *rest))

    if name == "skip":
        num = next_cut_number()
        left, right = _split(doc, cut, a, f"{ns}k{num}", words, bool(ns or replaying))
        cuts[index:index] = [left, right]
        sections = _extend_sections(doc, {key: right.id})
        updated = replace(
            doc, sections=sections, cuts=tuple(cuts), next_id=doc.next_id if ns else num + 1, counters={**doc.counters, ns + "k": num + 1}
        )
        lanes: dict[str, tuple[Op, ...]] = {}
        for field in set(FIELDS.values()):
            entries: tuple[Op, ...] = getattr(doc.tracks, field)
            lane: list[Op] = []
            for item in entries:
                args = item.args
                opts = options(args)
                if item.name == "mute" and opts.get("cut") == key:
                    left_mute = clipped(item, cuts[index])
                    right_mute = clipped(item, right)
                    if left_mute:
                        lane.append(left_mute)
                    if right_mute:
                        lane.append(replace(right_mute, id=f"{item.id}:{right.id}") if left_mute else right_mute)
                    continue
                if item.name == "transition":
                    if args[:2] == (key, "fade-out"):
                        args = (right.id, *args[1:])
                    elif args[1] == "dip" and (pair := PAIR.fullmatch(args[0])) and pair[1] == key:
                        args = (f"{right.id}:{pair[2]}", *args[1:])
                elif opts.get("to") == key:
                    args = tuple(f"to={right.id}" if x == f"to={key}" else x for x in args)
                elif args[0] == key and not opts.keys() & {"dur", "to"}:
                    if item.name in ("text", "place", "zoom", "layout", "cam", "mute", "duck"):
                        args = (*args, f"to={right.id}")
                    elif item.name == "audio-fx" and "ramp" not in opts:
                        # A split must never consume a branch-local track counter.
                        lane.append(item)
                        lane.append(replace(item, id=f"{item.id}:{right.id}", args=(right.id, *args[1:])))
                        continue
                lane.append(replace(item, args=args) if args != item.args else item)
            lanes[field] = tuple(lane)
        return replace(updated, tracks=replace(doc.tracks, **lanes))
    if name == "edge":
        if a[1] not in ("start", "end") or source_name(a[2]) != cut.source:
            raise Refused("Invalid edge or source", "ve show cuts")
        cut = replace(cut, **{a[1]: a[2]})
    if name == "drop" and doc.sections:
        positions = {c.id: i for i, c in enumerate(doc.cuts)}

        def shrink(token: str) -> str | None:
            if token == key:
                return None
            m = CUT_RANGE.fullmatch(token)
            if not m or key not in m.groups():
                return token
            other = m[2] if m[1] == key else m[1]
            if other == key or other not in positions:
                return None if other == key else token
            neighbor = doc.cuts[index + (1 if positions[other] > index else -1)].id
            if neighbor == other:
                return other
            return f"{neighbor}-{other}" if m[1] == key else f"{other}-{neighbor}"

        doc = replace(
            doc,
            sections=tuple(
                replace(sec, spans=tuple(s for token in sec.spans if (s := shrink(token))) or sec.spans) for sec in doc.sections
            ),
        )
    if name in ("edge", "drop"):
        kept: list[Op] = []
        for fx in doc.tracks.audio_fx:
            if fx.name != "mute" or options(fx.args).get("cut") != key:
                kept.append(fx)
            elif name == "edge" and (trimmed := clipped(fx, cut)):
                kept.append(trimmed)
        doc = replace(doc, tracks=replace(doc.tracks, audio_fx=tuple(kept)))
    if name in ("edge", "pace"):
        cuts.insert(index, replace(cut, **timing))
    if name == "move":
        if not a[1].isdigit() or int(a[1]) > len(cuts):
            raise Refused("Invalid position", "ve show cuts")
        cuts.insert(int(a[1]), cut)
    return replace(doc, cuts=tuple(cuts))


def apply_ops(
    doc: ProjectDoc,
    ops: Sequence[Op],
    namespace: str = "",
    *,
    words: dict[str, list[WordTiming]] | None = None,
) -> tuple[ProjectDoc, list[str]]:
    updated, changes, _ = apply_batch(doc, ops, namespace, words=words)
    return updated, changes


_APPEND_FIELDS = ("texts", "overlays", "zooms", "sfx", "music")


def _append_tracks(
    doc: ProjectDoc, ops: Sequence[Op], namespace: str, *, promote_to: ProjectDoc | None = None
) -> tuple[ProjectDoc, list[str]] | None:
    if len(ops) < 2:
        return None
    if any(FIELDS.get(op.name) not in _APPEND_FIELDS or not op.args for op in ops):
        return None
    # Ordered replay remaps branch-local references and checks both cut lists.
    if promote_to is not None and (
        doc.cuts != promote_to.cuts
        or any(
            op.args[0].startswith(namespace) or any(arg.startswith(("to=" + namespace, "cut=" + namespace)) for arg in op.args[1:])
            for op in ops
        )
    ):
        return None
    # Deduplicate against the branch, even when writing to main. Lanes
    # allocate IDs independently, but changes follow the original edit order.
    target = promote_to or doc
    counters = target.counters.copy()
    seen: dict[str, set[tuple[str, tuple[str, ...]]]] = {}
    added: dict[str, list[Op]] = {}
    changes: list[str] = []
    cuts: set[str] | None = None
    for op in ops:
        key = op.args[0]
        if CUT_ID.fullmatch(key):
            if cuts is None:
                cuts = {cut.id for cut in doc.cuts}
            if key not in cuts:
                raise Refused("Unknown cut", "ve show cuts")
        field = FIELDS[op.name]
        if field not in seen:
            items: tuple[Op, ...] = getattr(doc.tracks, field)
            seen[field] = {(item.name, item.args) for item in items if item.id.startswith(namespace)}
        identity = (op.name, op.args)
        if identity in seen[field]:
            continue
        seen[field].add(identity)
        prefix = ("" if promote_to is not None else namespace) + PREFIX[field]
        num = counters.get(prefix, 1)
        added.setdefault(field, []).append(replace(op, id=f"{prefix}{num}"))
        counters[prefix] = num + 1
        changes.append(op.name)
    if not added:
        return target, []
    lanes = {field: (*getattr(target.tracks, field), *ops_added) for field, ops_added in added.items()}
    return replace(target, tracks=replace(target.tracks, **lanes), counters=counters), changes


def _batch_framing(doc: ProjectDoc, ops: Sequence[Op], namespace: str) -> tuple[ProjectDoc, list[str]] | None:
    if len(ops) < 3 or any(not op.args for op in ops):
        return None

    # Both lanes share precedence. Reapplying an older choice moves it to
    # the end of its lane with its original ID, but still consumes a number.
    lanes = {"layouts": dict(enumerate(doc.tracks.layouts)), "cam_modes": dict(enumerate(doc.tracks.cam_modes))}
    latest = max((item.framing_order for lane in lanes.values() for item in lane.values()), default=0)
    positions: dict[tuple[str, tuple[str, ...]], int] = {}
    for field, lane in lanes.items():
        for i, item in lane.items():
            if item.id.startswith(namespace):
                identity = item.name, item.args
                if identity in positions or FIELDS.get(item.name) != field:
                    return None  # Ordered edits select the first of ambiguous legacy matches.
                positions[identity] = i

    cuts = {cut.id for cut in doc.cuts}
    counters = doc.counters.copy()
    changes: list[str] = []
    offset = max(map(len, lanes.values()))
    for i, op in enumerate(ops, offset):
        key = op.args[0]
        if CUT_ID.fullmatch(key) and key not in cuts:
            raise Refused("Unknown cut", "ve show cuts")
        field = FIELDS[op.name]
        lane = lanes[field]
        identity = op.name, op.args
        prefix = namespace + PREFIX[field]
        num = counters.get(prefix, 1)
        item_id = f"{prefix}{num}"
        if identity in positions:
            previous = lane[positions[identity]]
            if latest and previous.framing_order == latest:
                continue
            item_id = lane.pop(positions[identity]).id
        latest += 1
        positions[identity] = i
        lane[i] = replace(op, id=item_id, framing_order=latest)
        counters[prefix] = num + 1
        changes.append(op.name)
    tracks = replace(doc.tracks, layouts=tuple(lanes["layouts"].values()), cam_modes=tuple(lanes["cam_modes"].values()))
    return replace(doc, tracks=tracks, counters=counters), changes


def _batch_audio(doc: ProjectDoc, ops: Sequence[Op], namespace: str) -> tuple[ProjectDoc, list[str]] | None:
    # For a couple of edits, ordered lookup can stop before scanning a large lane.
    if len(ops) < 4 or any(FIELDS.get(op.name) != "audio_fx" for op in ops):
        return None

    items = doc.tracks.audio_fx
    if any(not item.args for item in items):
        return None  # Ordered edits can skip unrelated malformed effects.

    targets: set[tuple[str, str]] = set()
    cuts: set[str] | None = None
    for op in ops:
        key = op.args[0]
        owner = options(op.args).get("cut") if op.name == "mute" else None
        if owner or CUT_ID.fullmatch(key):
            if cuts is None:
                cuts = {cut.id for cut in doc.cuts}
            if (owner or key) not in cuts:
                raise Refused("Unknown cut", "ve show cuts")
        if op.name != "mute":
            targets.add((op.name, key))

    # Gains and ducks replace by target and track. Mutes accumulate, even across
    # branches, so keep their positions and deduplicate only local arguments.
    lane: dict[int | tuple[str, str, str], Op] = {}
    mutes: set[tuple[str, ...]] = set()
    for i, item in enumerate(items):
        if item.name == "mute" and item.id.startswith(namespace):
            mutes.add(item.args)
        if (item.name, item.args[0]) in targets:
            slot = effect_slot(item)
            if slot in lane:
                return None  # Ordered application resolves ambiguous existing effects.
            lane[slot] = item
        else:
            lane[i] = item

    prefix = namespace + PREFIX["audio_fx"]
    num = doc.counters.get(prefix, 1)
    changes: list[str] = []
    for i, op in enumerate(ops, len(items)):
        item_id = f"{prefix}{num}"
        if op.name == "mute":
            if op.args in mutes:
                continue
            mutes.add(op.args)
            lane[i] = replace(op, id=item_id)
        else:
            slot = effect_slot(op)
            old = lane.get(slot)
            if old and old.id.startswith(namespace):
                if old.args == op.args:
                    continue
                item_id = old.id
            # Replacements move to the end and consume a counter even when reusing an ID.
            lane.pop(slot, None)
            lane[slot] = replace(op, id=item_id)
        changes.append(op.name)
        num += 1
    if not changes:
        return doc, []
    tracks = replace(doc.tracks, audio_fx=tuple(lane.values()))
    return replace(doc, tracks=tracks, counters={**doc.counters, prefix: num}), changes


def _remove_tracks(doc: ProjectDoc, ops: Sequence[Op]) -> ProjectDoc | None:
    """Filter each lane once for bulk removals, including undo by author."""
    if len(ops) < 2 or not all(op.name == "remove" and op.args for op in ops):
        return None
    keys = {op.args[0] for op in ops}
    # Leave repeated requests, non-track targets and ambiguous IDs to ordered replay.
    if len(keys) != len(ops) or any("section:" + s.name in keys for s in doc.sections) or any(b.id in keys for b in doc.beats):
        return None
    found: set[str] = set()
    lanes: dict[str, tuple[Op, ...]] = {}
    for field in set(FIELDS.values()):
        items: tuple[Op, ...] = getattr(doc.tracks, field)
        kept: list[Op] = []
        for item in items:
            if item.id not in keys:
                kept.append(item)
            elif item.id in found:
                return None
            else:
                found.add(item.id)
        if len(kept) != len(items):
            lanes[field] = tuple(kept)
    if found != keys:
        return None
    return replace(doc, tracks=replace(doc.tracks, **lanes))


def _track_batch(op: Op) -> Callable[[ProjectDoc, Sequence[Op], str], tuple[ProjectDoc, list[str]] | None] | None:
    field = FIELDS.get(op.name)
    if field in _APPEND_FIELDS:
        return _append_tracks
    if field in ("layouts", "cam_modes"):
        return _batch_framing
    if field == "audio_fx":
        return _batch_audio
    return None


def apply_batch(
    doc: ProjectDoc, ops: Sequence[Op], namespace: str = "", *, words: dict[str, list[WordTiming]] | None = None
) -> tuple[ProjectDoc, list[str], tuple[Op, ...]]:
    changes: list[str]
    if (current := _remove_tracks(doc, ops)) is not None:
        changes, recorded = ["remove"] * len(ops), tuple(ops)
    elif not namespace and (current := _batch_skips(doc, ops, words)) is not None:
        changes, recorded = ["skip"] * len(ops), tuple(ops)
    else:
        # A layout after a voice match must not force every gain through
        # individual replay. Batch only consecutive edits on compatible lanes.
        current = doc
        changes = []
        log: list[Op] = []
        for batch, group in groupby(ops, _track_batch):
            run = list(group)
            if batch and (tracks := batch(current, run, namespace)):
                current, applied = tracks
                log.extend(run)
            else:
                current, applied, ordered = _apply_ordered(current, run, namespace, words)
                log.extend(ordered)
            changes.extend(applied)
        recorded = tuple(log)
    if current == doc:
        return doc, [], recorded
    return replace(current, rev=doc.rev + 1, parent_rev=None, state=transition(doc.state, "edit")), changes, recorded


def _apply_ordered(
    current: ProjectDoc, ops: Sequence[Op], namespace: str, words: dict[str, list[WordTiming]] | None
) -> tuple[ProjectDoc, list[str], tuple[Op, ...]]:
    recorded: list[Op] = []
    changes: list[str] = []
    unaccepted: Unaccepted | None = None
    for op in _keep_runs(ops):
        if isinstance(op, list):
            unaccepted = None
            current, added = _keeps(current, op, namespace)
            recorded.extend(op)
            changes.extend(["keep"] * len(added))
            continue
        # An accept changes nothing but the acceptance list, so a run of them shares one compile. Any other op ends the run.
        unaccepted = (unaccepted or Unaccepted(current, words)) if op.name == "accept" else None
        updated = _apply(current, op, namespace, words=words, unaccepted=unaccepted)
        # Store positional joins against the cuts at this step of the batch.
        if op.name == "transition" and op.args[1] == "dip" and op.args[0].startswith("j"):
            op = replace(op, args=(join_target(current, op.args[0]), *op.args[1:]))
        recorded.append(op)
        if updated != current:
            changes.append(op.name)
        current = updated
    return current, changes, tuple(recorded)


def versioned(doc: ProjectDoc, version: str | None) -> ProjectDoc:
    if version is None:
        return doc
    if version not in doc.versions:
        raise Refused("Unknown version", "ve show status")
    return replace(apply_ops(doc, doc.versions[version].ops, version + ":")[0], rev=doc.rev)


def replay(doc: ProjectDoc, name: str, main: ProjectDoc, words: dict[str, list[WordTiming]] | None = None) -> ProjectDoc:
    ops = doc.versions[name].ops
    if appended := _append_tracks(doc, ops, name + ":", promote_to=main):
        return appended[0]
    branch = doc
    ids: dict[str, str] = {}

    for op in _keep_runs(ops):
        if isinstance(op, list):
            branch, added = _keeps(branch, op, name + ":")
            if added:
                main, _ = _keeps(main, added, "", replaying=True)
                for local, promoted in zip(branch.cuts[-len(added) :], main.cuts[-len(added) :], strict=True):
                    ids[local.id] = promoted.id
            continue
        key, *rest = op.args
        if op.name == "section":
            for i, arg in enumerate(rest):
                if m := CUT_RANGE.fullmatch(arg):
                    rest[i] = f"{ids.get(m[1], m[1])}-{ids.get(m[2], m[2])}"
                else:
                    rest[i] = ids.get(arg, arg)
        if op.name == "accept":
            rest[0] = ids.get(rest[0], rest[0])
            if key == "MUTED_SPEECH":
                # Both the owner and the mute can have namespaced IDs.
                for cut in branch.cuts:
                    if rest[0].startswith(cut.id + ":"):
                        mute = rest[0][len(cut.id) + 1 :]
                        rest[0] = f"{ids.get(cut.id, cut.id)}:{ids.get(mute, mute)}"
                        break
        if op.name in ("keep", "beat"):
            for i, arg in enumerate(rest):
                if arg.startswith(("before=", "after=")):
                    side, anchor = arg.split("=", 1)
                    rest[i] = f"{side}={ids.get(anchor, anchor)}"
        for i, arg in enumerate(rest):
            if arg.startswith(("to=", "cut=")):
                flag, value = arg.split("=", 1)
                rest[i] = f"{flag}={ids.get(value, value)}"
        mapped_key = ids.get(key, key)
        if op.name == "transition" and rest[0] == "dip" and (pair := PAIR.fullmatch(key)):
            mapped_key = ":".join(ids.get(part, part) for part in pair.groups())
        mapped = replace(op, args=(mapped_key, *rest))
        if op.name == "accept" and op.id and ids:
            # Recompute only a still-valid acceptance. A stale patch must never
            # accept an unrelated edge that now occupies the same join number.
            unaccepted = Unaccepted(branch, words)
            for finding in unaccepted.timeline.findings:
                if finding.code == key and unaccepted.fingerprint(finding) == op.id:
                    target = rest[0] if key in ("MUTED_SPEECH", "CAM_DROPPED") else finding.at
                    mapped = replace(mapped, args=(key, target), id="")
                    break
        previous = branch
        branch = _apply(branch, op, name + ":", words=words)
        if branch == previous:
            continue
        # The branch already deduplicated its own writes. A matching main
        # item must not become the target of a later branch-local removal.
        main = _apply(main, mapped, "", replaying=True, words=words)
        if op.name in ("keep", "skip"):
            right = f"{name}:k{branch.counters[name + ':k'] - 1}"
            ids[right] = f"k{main.next_id - 1}"
            if op.name == "skip":
                for fx in branch.tracks.audio_fx:
                    if options(fx.args).get("cut") == right and fx.id.endswith(":" + right):
                        parent = fx.id.removesuffix(":" + right)
                        ids[fx.id] = f"{ids.get(parent, parent)}:{ids[right]}"
                    elif fx.args[0] == right:
                        ids[fx.id] = next(
                            item.id
                            for item in main.tracks.audio_fx
                            if effect_slot(item) == effect_slot(fx, ids[right])
                        )
        elif op.name == "beat":
            ids[branch.beats[-1].id] = main.beats[-1].id
        elif op.name in FIELDS or op.name == "air":
            field = FIELDS["mute" if op.name == "air" else op.name]
            ids[getattr(branch.tracks, field)[-1].id] = getattr(main.tracks, field)[-1].id
    return main
