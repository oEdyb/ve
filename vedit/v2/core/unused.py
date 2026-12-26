"""Unused footage lives on the source clock, independently of program order."""

import re
from typing import TypedDict

import msgspec
from msgspec.structs import replace

from .flow import midpoint
from .schema import Refused
from .timeline import CompiledTimeline, Shot, WordTiming, seconds
from .word_windows import word_windows


class Join(msgspec.Struct, frozen=True):
    join: str
    after: str
    before: str


class UnusedGap(msgspec.Struct, frozen=True):
    source: str
    start_s: float
    end_s: float
    start_frame: int
    end_frame: int
    left_ids: tuple[str, ...]
    right_ids: tuple[str, ...]
    joins: tuple[Join, ...]
    relation: str | None = None
    insert_after: str | None = None


def unused_gaps(t: CompiledTimeline, min_s: float = 2.0) -> tuple[list[UnusedGap], int]:
    gaps: list[UnusedGap] = []
    used = {c.source for c in t.doc.cuts}
    joins = {
        left.id: Join(f"j{i}", left.id, r.id)
        for i, (left, r) in enumerate(zip(t.shots, t.shots[1:], strict=False), 1)
        if left.source == r.source
    }
    by_source: dict[str, list[Shot]] = {}
    for shot in t.shots:
        by_source.setdefault(shot.source, []).append(shot)
    for key, src in t.doc.sources.items():
        if key not in used and src.role in {"camera", "microphone", "system", "dialogue"}:
            continue
        fps = src.fps_num / src.fps_den or t.fps
        size = src.frames or round(src.duration_s * fps)
        starts: dict[int, list[str]] = {}
        ends: dict[int, list[str]] = {}
        spans: list[tuple[int, int]] = []
        for s in by_source.get(key, ()):
            a, b = (max(0, min(size, round((x - src.offset_s) * fps))) for x in (s.start_s, s.end_s))
            starts.setdefault(a, []).append(s.id)
            ends.setdefault(b, []).append(s.id)
            spans.append((a, b))
        cursor = 0
        for a, b in [*sorted(spans), (size, size)]:
            if cursor < a:
                left = tuple(ends.get(cursor, ()))
                right = tuple(starts.get(a, ()))
                right_ids = set(right) if len(left) > 1 else right
                exact = tuple(joins[k] for k in left if k in joins and joins[k].before in right_ids)
                gaps.append(UnusedGap(key, src.offset_s + cursor / fps, src.offset_s + a / fps, cursor, a, left, right, exact))
            cursor = max(cursor, b)
    return filter_duration(gaps, min_s)


def filter_duration(gaps: list[UnusedGap], min_s: float) -> tuple[list[UnusedGap], int]:
    result = [g for g in gaps if g.end_s - g.start_s + 1e-9 >= min_s]
    return result, len(gaps) - len(result)


def source_range(t: CompiledTimeline, target: str) -> tuple[str, float, float]:
    key, sep, rest = target.partition("@")
    src = t.doc.sources.get(key)
    if not src:
        raise Refused(f"Unknown source {key}", "ve show status")
    fps = src.fps_num / src.fps_den or t.fps
    end = src.offset_s + (src.duration_s or src.frames / fps)
    if not sep:
        return key, src.offset_s, end
    a, _, b = rest.partition("-")
    b = b.removeprefix(key + "@")
    if all(re.fullmatch(r"f\d+|\d+(?:\.\d+)?s", x) for x in (a, b)):
        lo, hi = (seconds(x, key, {}, fps) for x in (a, b))
        if src.offset_s <= lo < hi <= end + 1e-8:
            return key, lo, min(hi, end)
    raise Refused(f"Invalid source range {target}", "ve show unused c0@1s-3s")


def target_gaps(t: CompiledTimeline, gaps: list[UnusedGap], target: str | None) -> list[UnusedGap]:
    if target is None:
        return gaps
    if re.fullmatch(r"j\d+", target):
        i = int(target[1:])
        if not 0 < i < len(t.shots):
            raise Refused(f"Unknown join {target}", "ve show cuts")
        left, right = t.shots[i - 1].id, t.shots[i].id
        for g in gaps:
            for j in g.joins:
                if j.join == target:
                    return [replace(g, relation="between", joins=(j,))]
        return [replace(g, relation="after_left", left_ids=(left,)) for g in gaps if left in g.left_ids] + [
            replace(g, relation="before_right", right_ids=(right,), left_ids=(), insert_after=left) for g in gaps if right in g.right_ids
        ]
    if any(s.id == target for s in t.shots):
        return [g for g in gaps if target in g.left_ids or target in g.right_ids]
    if re.fullmatch(r"(?:[\w-]+:)?k\d+", target):
        raise Refused(f"Unknown cut {target}", "ve show cuts")
    key, a, b = source_range(t, target)
    return [g for g in gaps if g.source == key and g.start_s < b and g.end_s > a]


def _pin(key: str, a: float, b: float) -> str:
    return f"{key}@{a:.2f}s-{key}@{b:.2f}s"


def _preview(ws: list[WordTiming]) -> str:
    text = " ".join(w.text for w in ws)
    return text if len(text) <= 170 else text[:100] + "…" + text[-55:]


def _phrases(key: str, ws: list[WordTiming], limit: int) -> list[dict[str, str]]:
    out: list[dict[str, str]] = []
    first = 0
    for i, w in enumerate(ws):
        if i + 1 == len(ws) or ws[i + 1].start_s - w.end_s >= 0.5 - 1e-9:
            out.append(dict(pin=_pin(key, ws[first].start_s, w.end_s), text=_preview(ws[first : i + 1])))
            if len(out) >= limit:
                break
            first = i + 1
    return out


def phrase_tokens(text: str) -> list[str]:
    return re.sub(r"[^\w\s]", "", text.casefold()).split()


class GapSpan(TypedDict):
    source: str
    start_s: float
    end_s: float


class GapRow(GapSpan, total=False):
    start_frame: int
    end_frame: int
    left_ids: tuple[str, ...]
    right_ids: tuple[str, ...]
    joins: tuple[Join, ...]
    relation: str | None
    pin: str
    after: str | None
    before: str
    join: str
    restore: str
    text: str | None
    transcript: bool
    match: str
    phrases: list[dict[str, str]]
    peaks: list[dict[str, object]]


def search_unused(
    gaps: list[UnusedGap], words: dict[str, list[WordTiming]], search: str | None = None, *, phrases: bool = False, limit: int = 20
) -> list[GapRow]:
    query = phrase_tokens(search or "")
    if search is not None and not query:
        raise Refused("Empty search phrase", "ve show unused --search TEXT")
    rows: list[GapRow] = []
    window = word_windows(words, midpoint)
    for g in gaps:
        key = g.source
        ws = [w for _, w in window(key, g.start_s, g.end_s)]
        row: GapRow = {"source": key, "start_s": g.start_s, "end_s": g.end_s}
        if query:
            tokens = [(token, w.start_s) for w in ws for token in phrase_tokens(w.text)]
            values = [v for v, _ in tokens]
            match = next((a for i, (v, a) in enumerate(tokens) if v == query[0] and values[i : i + len(query)] == query), None)
            if match is None:
                continue
            row["match"] = f"{key}@{match:.2f}s"
        after = g.insert_after or next(iter(g.left_ids), None)
        if g.joins and g.relation not in ("after_left", "before_right"):
            j = g.joins[0]
            after = j.after
            row.update(join=j.join, before=j.before)
        anchor = f" after={after}" if after else ""
        if not after and g.right_ids:
            row["before"] = g.right_ids[0]
            anchor = f" before={g.right_ids[0]}"
        pin = _pin(key, g.start_s, g.end_s)
        row.update(
            start_frame=g.start_frame,
            end_frame=g.end_frame,
            left_ids=g.left_ids[:limit],
            right_ids=g.right_ids[:limit],
            joins=g.joins[:limit],
            relation=g.relation,
            pin=pin,
            after=after,
            restore=f"keep {key}@{g.start_s:.2f}s {key}@{g.end_s:.2f}s" + anchor,
            text=_preview(ws) if key in words else None,
            transcript=key in words,
        )
        if phrases:
            row["phrases"] = _phrases(key, ws, limit)
        rows.append(row)
    return rows
