"""Take-clock interval arithmetic shared by editorial views and beat verification."""

from __future__ import annotations

import math
from bisect import bisect_left, bisect_right
from collections.abc import Iterable
from typing import TYPE_CHECKING, Literal

import msgspec

from .ops import WordTiming

if TYPE_CHECKING:
    from .timeline import CompiledTimeline

Interval = tuple[float, float]


class IndexEvent(msgspec.Struct, frozen=True):
    start: float
    end: float
    kind: str
    text: str = ""
    confidence: float = 1
    roles: tuple[str, ...] = ()


class SourceIndex(msgspec.Struct, frozen=True):
    v: Literal[1]
    source_sha256: str
    clock: Literal["take_seconds"]
    producer: str
    events: tuple[IndexEvent, ...]


def allowed_event(ev: IndexEvent, allowed_roles: tuple[str, ...]) -> bool:
    return not allowed_roles or (bool(ev.roles) and set(ev.roles) <= set(allowed_roles))


def merge(intervals: Iterable[Interval]) -> list[Interval]:
    result: list[Interval] = []
    for a, b in sorted(intervals):
        if b <= a:
            continue
        if result and result[-1][1] >= a:
            result[-1] = (result[-1][0], max(result[-1][1], b))
        else:
            result.append((a, b))
    return result


def kept(t: CompiledTimeline, src: str) -> list[Interval]:
    return merge((s.start_s, s.end_s) for s in t.shots if s.source == src)


def omitted(intervals: list[Interval], a: float, b: float) -> list[Interval]:
    gaps: list[Interval] = []
    # Merged intervals have increasing ends. Skip those ending at or before the window.
    first = bisect_right(intervals, a, key=lambda span: span[1])
    for i in range(first, len(intervals)):
        lo, hi = intervals[i]
        if lo >= b:
            break
        if lo > a:
            gaps.append((a, lo))
        a = max(a, hi)
    if a < b:
        gaps.append((a, b))
    return gaps


def fraction(intervals: list[Interval], a: float, b: float) -> float:
    # Kept intervals are merged, so at most one earlier start can overlap.
    first = max(0, bisect_right(intervals, (a, float("inf"))) - 1)
    if a == b:
        return float(bool(intervals) and intervals[first][0] <= a < intervals[first][1])
    last = bisect_left(intervals, (b,), lo=first)
    return min(1.0, sum(max(0.0, min(hi, b) - max(lo, a)) for lo, hi in intervals[first:last]) / (b - a))


def raw_pin(src: str, a: float, b: float) -> str:
    return f"{src}@{a:.2f}s-{src}@{b:.2f}s"


class Hit(msgspec.Struct, frozen=True):
    source: str
    start: float
    end: float
    kind: str
    text: str
    confidence: float
    roles: tuple[str, ...]
    status: str
    overlap: float
    pin: str
    nearest_cut: str | None
    nearest_join: str | None
    context: str


def overlap_index(spans: Iterable[Interval]) -> list[Interval]:
    # Words may be points and saved restrictions may be reversed. Keep strict
    # comparisons: among starts before the event ends, only the greatest end matters.
    index: list[Interval] = []
    for start, end in sorted((a, b) for a, b in spans if not math.isnan(a) and not math.isnan(b)):
        if not index or end > index[-1][1]:
            index.append((start, end))
    return index


def overlaps(start: float, end: float, spans: list[Interval]) -> bool:
    # Both starts and ends are ordered. Touching edges do not overlap.
    pos = bisect_left(spans, (end,))
    return bool(pos and spans[pos - 1][1] > start)


def visible_words(t: CompiledTimeline, src: str, words: list[WordTiming]) -> list[WordTiming]:
    from .review import same_take

    hidden = overlap_index(
        (r.start_s, r.end_s)
        for x in t.doc.sections
        for r in x.sources
        if r.roles and not {"microphone", "dialogue"}.intersection(r.roles) and same_take(t, src, r.source)
    )
    if not hidden:
        return words

    def visible(w: WordTiming) -> bool:
        """A word ending exactly at a restricted start is hidden too."""
        if math.isnan(w.start_s) or math.isnan(w.end_s):
            return True
        pos = bisect_right(hidden, (w.end_s, math.inf))
        return not pos or hidden[pos - 1][1] <= w.start_s

    return [w for w in words if visible(w)]


# Take time, edit order, cut or join label.
Edge = tuple[float, int, str]


def nearest_edge(edges: list[Edge], event: IndexEvent) -> str | None:
    # Distance increases away from the event in either direction. Keep all
    # ties (including edges inside the event) in original timeline order.
    pivot = bisect_left(edges, (event.start,))
    best: tuple[float, int, str] | None = None
    for side in (range(pivot - 1, -1, -1), range(pivot, len(edges))):
        for i in side:
            at, order, label = edges[i]
            distance = max(0.0, event.start - at, at - event.end)
            if best is not None and distance > best[0]:
                break
            candidate = (distance, order, label)
            if best is None or candidate < best:
                best = candidate
    return best[2] if best else None


def hits(t: CompiledTimeline, words: dict[str, list[WordTiming]], indexes: dict[str, SourceIndex]) -> list[Hit]:
    rows: list[Hit] = []
    for src, index in sorted(indexes.items()):
        intervals = kept(t, src)
        transcript = sorted(visible_words(t, src, words.get(src, [])), key=lambda w: w.start_s + w.end_s)
        midpoints = [(w.start_s + w.end_s) / 2 for w in transcript]
        cuts: list[Edge] = []
        joins: list[Edge] = []
        for i, shot in enumerate(t.shots):
            if shot.source != src:
                continue
            for j, at in enumerate((shot.start_s, shot.end_s)):
                cuts.append((at, i, shot.id))
                if 0 < i + j < len(t.shots):
                    joins.append((at, i + j, f"j{i + j}"))
        cuts.sort()
        joins.sort()
        for ev in sorted(index.events, key=lambda e: (e.start, e.end, e.kind)):
            pct = fraction(intervals, ev.start, ev.end)
            state = "unused" if not pct else "used" if pct >= 1 - 1e-9 else "partial"
            first, last = bisect_left(midpoints, ev.start - 2), bisect_left(midpoints, ev.end + 2)
            context = " ".join(w.text for w in transcript[first:last])
            rows.append(
                Hit(
                    src,
                    ev.start,
                    ev.end,
                    ev.kind,
                    ev.text,
                    ev.confidence,
                    ev.roles,
                    state,
                    pct,
                    raw_pin(src, ev.start, ev.end),
                    nearest_edge(cuts, ev),
                    nearest_edge(joins, ev),
                    context,
                )
            )
    return rows


def hits_in_span(t: CompiledTimeline, rows: list[Hit], start: int, end: int) -> list[Hit]:
    if not rows:
        return []
    windows: dict[str, list[Interval]] = {}
    for shot in t.shots:
        a, b = max(start, shot.start_frame), min(end, shot.end_frame)
        if a < b:
            windows.setdefault(shot.source, []).append((shot.source_at(a, t.fps), shot.source_at(b, t.fps)))

    # Repeated shots can overlap or run out of source order. Keep the furthest
    # end for each prefix, without merging touching windows across point events.
    for spans in windows.values():
        spans.sort()
        for i in range(1, len(spans)):
            lo, hi = spans[i]
            spans[i] = lo, max(hi, spans[i - 1][1])

    result: list[Hit] = []
    for row in rows:
        if spans := windows.get(row.source):
            count = bisect_left(spans, (row.end,))
            if count and spans[count - 1][1] > row.start:
                result.append(row)
    return result
