from collections.abc import Mapping

from msgspec.structs import replace

from .ops import FIELDS, versioned
from .schema import Op, ProjectDoc
from .timeline import CompiledTimeline


def diff_docs(a: ProjectDoc | None, b: ProjectDoc, alt: str | None = None) -> dict[str, str]:
    old = versioned(a, alt) if a is not None else ProjectDoc()
    new = versioned(b, alt)
    counts: dict[str, str] = {}

    def compare(key: str, left: Mapping[str, object], right: Mapping[str, object], ordered: bool = False) -> None:
        common = left.keys() & right.keys()
        changed = {k for k in common if left[k] != right[k]}
        if ordered:
            before = [k for k in left if k in common]
            after = [k for k in right if k in common]
            changed.update(x for x, y in zip(before, after, strict=True) if x != y)
        values = (len(right) - len(common), len(left) - len(common), len(changed))
        if any(values):
            counts[key] = " ".join(f"{sign}{n}" for sign, n in zip("+-~", values, strict=True) if n)

    compare("sections", {x.name: x for x in old.sections}, {x.name: x for x in new.sections}, True)
    compare("beats", {x.id: x for x in old.beats}, {x.id: x for x in new.beats}, True)
    compare("cuts", {c.id: c for c in old.cuts}, {c.id: c for c in new.cuts}, True)
    for field in dict.fromkeys(FIELDS.values()):
        left: tuple[Op, ...] = getattr(old.tracks, field)
        right: tuple[Op, ...] = getattr(new.tracks, field)
        compare(field, {o.id: o for o in left}, {o.id: o for o in right}, True)
    compare("assets", old.assets, new.assets)
    compare("over", old.over, new.over)
    if alt is None:
        compare("versions", old.versions, new.versions)
    return counts


def _spans(t: CompiledTimeline) -> dict[tuple[str, str], tuple[float, float, object]]:
    spans: dict[tuple[str, str], tuple[float, float, object]] = {}
    cuts = {c.id: c for c in t.doc.cuts}
    for shot in t.shots:
        cut = cuts.get(shot.id)
        content = (
            shot.source,
            round(shot.start_s, 4),
            round(shot.end_s, 4),
            shot.speed,
            cut.audio_lead_s if cut else 0,
            cut.audio_trail_s if cut else 0,
        )
        spans["cut", shot.id] = (shot.start_frame / t.fps, shot.end_frame / t.fps, content)
    for op, start, end in t.pins:
        spans[op.name, op.id] = (start / t.fps, end / t.fps, (op.name, op.args, end - start))
    return spans


def diff_timelines(a: CompiledTimeline, b: CompiledTimeline) -> dict[str, object]:
    old, new = _spans(a), _spans(b)
    # Compare relative order only among surviving cuts so inserts and deletions don't ripple.
    common = old.keys() & new.keys()
    before = [key for key in old if key[0] == "cut" and key in common]
    after = [key for key in new if key[0] == "cut" and key in common]
    moved = {x for x, y in zip(before, after, strict=True) if x != y}
    spans: list[tuple[float, float, str, str]] = []
    for key in old.keys() | new.keys():
        if key in common and key not in moved and old[key][2] == new[key][2]:
            continue
        side = "both" if key in common else "a" if key in old else "b"
        start, end, _ = new[key] if key in new else old[key]
        spans.append((start, end, key[0], side))
    return dict(
        duration_delta_s=b.frames / b.fps - a.frames / a.fps,
        counts=diff_docs(replace(a.doc, versions={}), replace(b.doc, versions={})),
        changed_spans=[dict(start_s=start, end_s=end, kind=kind, side=side) for start, end, kind, side in sorted(spans)],
    )
