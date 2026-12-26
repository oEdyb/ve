"""Write boundaries and optimistic concurrency on compiled program frames."""

from bisect import bisect_left
from collections.abc import Iterable, Mapping

from msgspec.structs import replace

from .index import Interval, merge
from .ops import FIELDS, HELP, effect_slot, options, replay, versioned
from .review import section_frames
from .schema import RANGE, AssetItem, Conflict, Op, ProjectDoc, Refused, Tracks, parse_pin, transition
from .timeline import CompiledTimeline, WordTiming, compile_timeline, resolve

CUTS = {"air", "skip", "keep", "drop", "edge", "pace", "move"}
LANES = {"cuts": CUTS, "audio": {"sfx", "music", "audio-fx", "mute", "duck"}}
LANES["visuals"] = FIELDS.keys() - LANES["audio"]
Words = dict[str, list[WordTiming]]
Pin = tuple[Op, int, int]
TRACKS = "ve show tracks"


def items(doc: ProjectDoc) -> dict[str, Op]:
    return {o.id: o for field in Tracks.__struct_fields__ for o in getattr(doc.tracks, field)}


def _asset_span(raw: str, t: CompiledTimeline, words: Words) -> tuple[int, int] | None:
    if not raw:
        return None
    a, sep, b = raw.partition("-")
    if sep and a.isdigit() and b.isdigit():
        return int(a), int(b)
    if (m := RANGE.fullmatch(raw)) and all(parse_pin(p).kind in ("time", "frame") for p in m.groups()):
        return resolve(t, m[1], words), resolve(t, m[2], words)
    return None


def _referenced_assets(ops: Iterable[Op]) -> set[str]:
    refs: set[str] = set()
    for op in ops:
        if op.name in ("place", "music", "sfx"):
            refs.add(op.args[1])
        matte = options(op.args).get("matte")
        if matte:
            refs.add(matte)
    return refs


def check_scope(
    scopes: list[str],
    ops: tuple[Op, ...],
    before: CompiledTimeline,
    after: CompiledTimeline,
    words: Words,
    assets: Mapping[str, AssetItem] | None = None,
) -> None:
    spans: list[tuple[int, int]] = []
    allowed: set[str] = set()
    shots = {s.id: (s.start_frame, s.end_frame) for s in before.shots}
    for token in (s.strip() for group in scopes for s in group.split(",")):
        if token.startswith("section:"):
            resolved = section_frames(before, token[8:], words)
            if not resolved:
                raise Refused("Out of scope: empty section", HELP)
            spans.extend(resolved)
        elif token in LANES:
            allowed.update(LANES[token])
        elif token in shots:
            spans.append(shots[token])
        elif (m := RANGE.fullmatch(token)) and all(parse_pin(p).kind in ("time", "frame") for p in m.groups()):
            lo, hi = resolve(before, m[1], words), resolve(before, m[2], words)
            if lo >= hi:
                raise Refused(f"Out of scope: invalid scope {token}", HELP)
            spans.append((lo, hi))
        else:
            raise Refused(f"Out of scope: invalid scope {token}", HELP)

    # A dip can straddle two separately authorized adjacent cuts.
    merged: list[tuple[int, int]] = []
    for lo, hi in sorted(spans):
        if merged and lo <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(hi, merged[-1][1]))
        else:
            merged.append((lo, hi))

    def check(key: str, span: tuple[int, int] | None) -> None:
        if spans and (not span or not any(a <= span[0] and span[1] <= b for a, b in merged)):
            raise Refused(f"Out of scope: {key} {span}", TRACKS)

    old = items(before.doc)
    old_pins = {o.id: (lo, hi) for o, lo, hi in before.pins}
    touched: set[str] = set()
    for op in ops:
        key = op.args[0]
        if op.name == "remove":
            if key not in old:
                raise Refused(f"Out of scope: remove {key}", TRACKS)
            check(key, old_pins.get(key))
            op = old[key]
        if op.name not in (allowed or (FIELDS.keys() | CUTS)):
            raise Refused(f"Out of scope: {op.name}", HELP)
        if op.name in CUTS - {"keep"}:
            touched.add(key)
            check(key, shots.get(key))
    new = items(after.doc)
    new_pins = {o.id: (lo, hi) for o, lo, hi in after.pins}
    for key in old.keys() - new.keys():
        owned = old[key].name == "mute" and options(old[key].args).get("cut") in touched
        if not owned and old[key].name not in (allowed or (FIELDS.keys() | CUTS)):
            raise Refused(f"Out of scope: {old[key].name}", HELP)
        check(key, old_pins.get(key))
    for key, item in new.items():
        if old.get(key) != item:
            check(key, new_pins.get(key))
    op_assets = _referenced_assets(ops)
    for key, asset in (assets or {}).items():
        if before.doc.assets.get(key) == asset:
            continue
        if allowed and not (allowed & LANES["visuals"]):
            raise Refused(f"Out of scope: asset {key}", TRACKS)
        if spans:
            users = [
                (lo, hi)
                for pins_src in (before.pins, after.pins)
                for o, lo, hi in pins_src
                if (o.name in ("place", "music", "sfx") and o.args[1] == key) or options(o.args).get("matte") == key
            ]
            for span in users:
                check(key, span)
            parsed = _asset_span(asset.span, before, words)
            if parsed is not None:
                check(key, parsed)
            elif not users and key not in op_assets:
                raise Refused(f"Out of scope: asset {key}", TRACKS)
    final = {s.id: (s.start_frame, s.end_frame) for s in after.shots}
    for cut in after.doc.cuts:
        if cut.id in touched or cut.id not in shots:
            check(cut.id, final.get(cut.id))
    if spans:
        for cid, span in shots.items():
            if cid not in touched and final.get(cid) != span:
                raise Refused(f"Out of scope: edit ripples {cid}", "ve show cuts")


def _check_pair(field: str, left: Pin, right: Pin) -> None:
    x, a, b = left
    y, c, d = right
    if x.name == "audio-fx" and x.args[0] == y.args[0]:
        raise Conflict(f"audio-fx target {x.args[0]} ({x.id}, {y.id})", TRACKS)
    if max(a, c) < min(b, d):
        raise Conflict(f"{field}: {x.id} [{a},{b}) overlaps {y.id} [{c},{d})", TRACKS)


def collide(left: Iterable[Pin], right: Iterable[Pin]) -> None:
    by_field: dict[str, list[Pin]] = {}
    for pin in right:
        by_field.setdefault(FIELDS[pin[0].name], []).append(pin)

    coverage: dict[tuple[str, str, str], tuple[list[Pin], list[Interval], set[str]]] = {}
    for incoming in left:
        x, a, b = incoming
        field = FIELDS[x.name]
        candidates = by_field.get(field)
        if not candidates:
            continue
        lane, target, track = effect_slot(x) if field == "audio_fx" else ("", "", "")
        key = field, lane, track
        if key not in coverage:
            targets: set[str] = set()
            if field == "audio_fx":
                compatible: list[Pin] = []
                for pin in candidates:
                    other_lane, other_target, other_track = effect_slot(pin[0])
                    if lane == other_lane and {track, other_track} != {"microphone", "system"}:
                        _check_pair(field, incoming, pin)
                        compatible.append(pin)
                        targets.add(other_target)
                candidates = compatible
            coverage[key] = candidates, merge((c, d) for _, c, d in candidates), targets
            if field == "audio_fx":
                continue
        candidates, spans, targets = coverage[key]
        same_target = x.name == "audio-fx" and target in targets
        end = bisect_left(spans, (b,))
        if not same_target and (not end or spans[end - 1][1] <= a or b <= a):
            continue

        for pin in candidates:
            _check_pair(field, incoming, pin)


def check_merge(base: ProjectDoc, head: ProjectDoc, ops: tuple[Op, ...], assets: Iterable[str], words: Words) -> None:
    for field in ("cuts", "sources", "canvas"):
        if getattr(base, field) != getattr(head, field):
            raise Conflict(f"Changed {field}", "ve show status")
    for key in set(assets) | _referenced_assets(ops):
        if base.assets.get(key) != head.assets.get(key):
            raise Conflict(f"Changed asset {key}", TRACKS)
    old_sections = {s.name: s for s in base.sections}
    new_sections = {s.name: s for s in head.sections}
    old_beats = {b.id: b for b in base.beats}
    new_beats = {b.id: b for b in head.beats}
    old, new = items(base), items(head)
    changed = {k for k in old.keys() | new.keys() if old.get(k) != new.get(k)}
    incoming: list[Pin] = []
    fields: dict[str, list[Op]] = {}
    current = compile_timeline(head, words)
    pins_by_id: dict[str, list[Pin]] | None = None
    cut_ids = {c.id for c in head.cuts}
    for op in ops:
        if op.name in CUTS | {"words", "promote", "merge", "accept"}:
            raise Conflict(f"Cannot rebase {op.name}", HELP)
        if op.name == "section":
            if old_sections.get(op.args[0]) != new_sections.get(op.args[0]):
                raise Conflict(f"Changed section {op.args[0]}", "ve show sections")
        elif op.name == "index":
            if base.sections != head.sections:
                raise Conflict("Changed sections", "ve show sections")
        elif op.name == "beat":
            if base.beats != head.beats:
                raise Conflict("Changed beats", "ve show beats")
        elif op.name == "remove":
            target = op.args[0]
            if target.startswith("section:"):
                name = target[8:]
                if old_sections.get(name) != new_sections.get(name):
                    raise Conflict(f"Changed section {name}", "ve show sections")
            elif target in old_beats or target in new_beats:
                if old_beats.get(target) != new_beats.get(target):
                    raise Conflict(f"Changed beat {target}", "ve show beats")
            else:
                if target in changed:
                    raise Conflict(f"Changed item {target}", TRACKS)
                if pins_by_id is None:
                    pins_by_id = {}
                    for pin in current.pins:
                        pins_by_id.setdefault(pin[0].id, []).append(pin)
                incoming.extend(pins_by_id.get(target, ()))
        elif op.name in FIELDS:
            fields.setdefault(FIELDS[op.name], []).append(replace(op, id=op.name))
    # Compile the batch in isolation so even idempotent writes are checked.
    tracks = replace(Tracks(), **{k: tuple(v) for k, v in fields.items()})
    batch = compile_timeline(replace(head, tracks=tracks), words)
    for finding in batch.findings:
        if finding.code == "PIN_DRIFT" and finding.at not in cut_ids:
            raise Conflict(f"Unresolved target {finding.at}", TRACKS)
    incoming.extend(batch.pins)
    for t in (compile_timeline(base, words), current):
        collide(incoming, (p for p in t.pins if p[0].id in changed))


def integrate(doc: ProjectDoc, op: Op, words: Words) -> tuple[ProjectDoc, list[str]]:
    names = op.args
    if len(set(names)) != len(names) or not set(names) <= doc.versions.keys():
        raise Refused("Expected unique existing versions", "ve show status")
    if op.name == "merge":
        existing = compile_timeline(doc, words).pins
        removed: set[str] = set()
        previous: list[Pin] = []
        for name in names:
            patch = doc.versions[name].ops
            branch_removed: set[str] = set()
            branch_afx: set[tuple[str, str, str]] = set()
            for item in patch:
                if item.name not in FIELDS and item.name != "remove":
                    raise Conflict(f"{name} contains {item.name}", HELP)
                if item.name == "remove":
                    key = item.args[0]
                    if key in removed:
                        raise Conflict(f"Conflicting remove {key}", TRACKS)
                    removed.add(key)
                    branch_removed.add(key)
                elif item.name in ("audio-fx", "duck"):
                    branch_afx.add(effect_slot(item))
            try:
                branch = versioned(doc, name)
            except Refused as e:
                raise Conflict(f"Cannot replay {name}: {e}", TRACKS) from e
            added = [p for p in compile_timeline(branch, words).pins if p[0].id.startswith(name + ":")]
            if len(added) != sum(k.startswith(name + ":") for k in items(branch)):
                raise Conflict(f"Unresolved track in {name}", TRACKS)
            remaining = [p for p in existing if p[0].id not in branch_removed and effect_slot(p[0]) not in branch_afx]
            collide(added, remaining)
            collide(added, previous)
            previous.extend(added)
    main = doc
    for name in names:
        main = replay(doc, name, main, words)
    versions = {k: v for k, v in main.versions.items() if k not in names}
    return replace(main, versions=versions, rev=doc.rev + 1, parent_rev=None, state=transition(doc.state, "edit")), [op.name]
