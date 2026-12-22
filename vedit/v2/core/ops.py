import math
import re
import shlex
from collections.abc import Sequence

from msgspec.structs import replace

from .schema import RANGE, AcceptedFinding, CutItem, Op, ProjectDoc, Refused, VersionPatch, parse_pin, transition

FIELDS = {
    "place": "overlays",
    "layout": "layouts",
    "zoom": "zooms",
    "cam": "cam_modes",
    "text": "texts",
    "hook": "texts",
    "sfx": "sfx",
    "music": "music",
    "audio-fx": "audio_fx",
}
PREFIX = dict(zip(FIELDS.values(), ("ov", "l", "z", "cam", "t", "t", "sfx", "music", "afx"), strict=True))
ARITY = {
    "keep": (1, 2),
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
HELP = "ve show schema"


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
        if a.startswith(("dur=", "to=", "lead=", "trail=", "speed=", "fx=", "fy=", "follow=", "ease=", "depth=", "matte="))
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


def gain_db(op: Op) -> float:
    return float(op.args[1][5:].removesuffix("dB"))


def parse_op(line: str) -> Op:
    try:
        parts = shlex.split(line)
    except ValueError as e:
        raise Refused(str(e), HELP) from e
    if not parts or parts[0] not in FIELDS | ARITY:
        raise Refused(f"Unknown operation {line}", HELP)
    name, *args = parts
    flags = ("speed=", "lead=", "trail=") if name in ("keep", "pace", "edge") else ("dur=", "to=") if name in FIELDS else ()
    if name == "zoom":
        flags += ("fx=", "fy=", "follow=", "ease=")
    if name in ("text", "place", "hook"):
        flags += ("depth=", "matte=")
    params = [x for x in args if x.startswith(flags)]
    args = [x for x in args if not x.startswith(flags)]
    opts = options(tuple(params))
    if name == "keep" and len(args) == 3:
        source_name(args[1])
        if args[0] == source_name(args[1]):
            args = args[1:]
    if name == "hook" and args:
        try:
            parse_pin(args[0])
        except Refused:
            if not re.fullmatch(r"(?:[\w-]+:)?k\d+", args[0]):
                args.insert(0, "0s")
    lo, hi = ARITY.get(name, (2, 100 if name in ("text", "hook") else 2))
    if not lo <= len(args) <= hi or len(opts) != len(params) or ("dur" in opts and "to" in opts) or (name == "pace" and not params):
        raise Refused(f"Wrong arguments for {name}", HELP)
    if name in FIELDS and not re.fullmatch(r"(?:[\w-]+:)?k\d+", args[0]):
        parse_pin(args[0])
    if name == "keep":
        if len(args) == 1:
            if parse_pin(args[0]).kind != "range":
                source_name(args[0])
                raise Refused("Expected range", HELP)
            args = list(split_range(args[0]))
        if source_name(args[0]) != source_name(args[1]):
            raise Refused("Mixed source clocks", HELP)
    if name == "edge":
        source_name(args[2])
    if name in ("version", "promote", "merge") and not all(re.fullmatch(r"[\w-]+", arg) for arg in args):
        raise Refused("Invalid version", HELP)
    try:
        for k, v in opts.items():
            if k in ("depth", "matte"):
                if not v or (k == "depth" and v not in ("front", "behind")):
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
                parse_pin(v)
                continue
            if k == "dur" and parse_pin(v).kind != "time":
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


def _apply(doc: ProjectDoc, op: Op, ns: str, *, replaying: bool = False) -> ProjectDoc:
    name, a = op.name, op.args
    key = a[0]
    if name in ("merge", "promote"):
        raise Refused("Use a standalone branch operation", HELP)
    if name == "version":
        if key == "main":
            raise Refused("Reserved version name: main", "ve do --help")
        return replace(doc, versions={key: VersionPatch(), **doc.versions})
    if name == "accept":
        return replace(doc, accepted=tuple(dict.fromkeys((*doc.accepted, AcceptedFinding(*a)))))
    if name == "remove":
        for field in set(FIELDS.values()):
            entries: tuple[Op, ...] = getattr(doc.tracks, field)
            if any(i.id == key for i in entries):
                return replace(doc, tracks=replace(doc.tracks, **{field: tuple(i for i in entries if i.id != key)}))
        raise Refused("Unknown track item", "ve show tracks")
    if name in FIELDS:
        if re.fullmatch(r"(?:[\w-]+:)?k\d+", key) and not any(c.id == key for c in doc.cuts):
            raise Refused("Unknown cut", "ve show cuts")
        field = FIELDS[name]
        items: tuple[Op, ...] = getattr(doc.tracks, field)
        if not replaying and any((i.name, i.args) == (name, a) and i.id.startswith(ns) for i in items):
            return doc
        prefix = ns + PREFIX[field]
        num = doc.counters.get(prefix, 1)
        item_id = f"{prefix}{num}"
        if name == "audio-fx":
            old = next((i for i in items if i.args[0] == key), None)
            if old and old.id.startswith(ns):
                item_id = old.id
            items = tuple(i for i in items if i.args[0] != key)
        return replace(
            doc, counters={**doc.counters, prefix: num + 1}, tracks=replace(doc.tracks, **{field: (*items, replace(op, id=item_id))})
        )
    cuts = list(doc.cuts)
    timing = {dict(speed="speed", lead="audio_lead_s", trail="audio_trail_s")[k]: float(v.removesuffix("s")) for k, v in options(a).items()}
    if name == "keep":
        source = source_name(key)
        if source not in doc.sources:
            raise Refused(f"Unknown source {source}", "ve show status")
        if not replaying and any(c.id.startswith(ns) and (c.source, c.start, c.end) == (source, key, a[1]) for c in cuts):
            return doc
        num = doc.counters.get(ns + "k", 1) if ns else doc.next_id
        while any(c.id == f"{ns}k{num}" for c in cuts):
            num += 1
        cut = replace(CutItem(f"{ns}k{num}", source, key, a[1], by=op.by), **timing)
        return replace(doc, cuts=(*cuts, cut), next_id=doc.next_id if ns else num + 1, counters={**doc.counters, ns + "k": num + 1})
    index = next((i for i, c in enumerate(cuts) if c.id == key), None)
    if index is None:
        raise Refused("Unknown cut", "ve show cuts")
    cut = cuts.pop(index)
    cut = replace(cut, by=op.by or cut.by)
    if name == "edge":
        if a[1] not in ("start", "end") or source_name(a[2]) != cut.source:
            raise Refused("Invalid edge or source", "ve show cuts")
        cut = replace(cut, **{a[1]: a[2]})
    if name in ("edge", "pace"):
        cuts.insert(index, replace(cut, **timing))
    if name == "move":
        if not a[1].isdigit() or int(a[1]) > len(cuts):
            raise Refused("Invalid position", "ve show cuts")
        cuts.insert(int(a[1]), cut)
    return replace(doc, cuts=tuple(cuts))


def apply_ops(doc: ProjectDoc, ops: Sequence[Op], namespace: str = "") -> tuple[ProjectDoc, list[str]]:
    current = doc
    changes: list[str] = []
    for op in ops:
        updated = _apply(current, op, namespace)
        if updated != current:
            changes.append(op.name)
        current = updated
    if current == doc:
        return doc, []
    return replace(current, rev=doc.rev + 1, parent_rev=None, state=transition(doc.state, "edit")), changes


def versioned(doc: ProjectDoc, version: str | None) -> ProjectDoc:
    if version is None:
        return doc
    if version not in doc.versions:
        raise Refused("Unknown version", "ve show status")
    return replace(apply_ops(doc, doc.versions[version].ops, version + ":")[0], rev=doc.rev)


def replay(doc: ProjectDoc, name: str, main: ProjectDoc) -> ProjectDoc:
    branch = doc
    ids: dict[str, str] = {}

    for op in doc.versions[name].ops:
        key, *rest = op.args
        mapped = replace(op, args=(ids.get(key, key), *rest))
        previous = branch
        branch = _apply(branch, op, name + ":")
        if branch == previous:
            continue
        # The branch already deduplicated its own writes. A matching main
        # item must not become the target of a later branch-local removal.
        main = _apply(main, mapped, "", replaying=True)
        if op.name == "keep":
            ids[branch.cuts[-1].id] = main.cuts[-1].id
        elif op.name in FIELDS:
            field = FIELDS[op.name]
            ids[getattr(branch.tracks, field)[-1].id] = getattr(main.tracks, field)[-1].id
    return main
