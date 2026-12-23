"""Take-clock interval arithmetic shared by editorial views and beat verification."""

from __future__ import annotations

from bisect import bisect_left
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
    for lo, hi in intervals:
        if lo >= b:
            break
        if lo > a:
            gaps.append((a, lo))
        a = max(a, hi)
    if a < b:
        gaps.append((a, b))
    return gaps


def fraction(intervals: list[Interval], a: float, b: float) -> float:
    if a == b:
        return float(any(lo <= a < hi for lo, hi in intervals))
    return min(1.0, sum(max(0.0, min(hi, b) - max(lo, a)) for lo, hi in intervals) / (b - a))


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


def visible_words(t: CompiledTimeline, src: str, words: list[WordTiming]) -> list[WordTiming]:
    from .review import same_take

    hidden = [
        r
        for x in t.doc.sections
        for r in x.sources
        if r.roles and not {"microphone", "dialogue"}.intersection(r.roles) and same_take(t, src, r.source)
    ]
    return [w for w in words if not any(w.start_s < r.end_s and w.end_s >= r.start_s for r in hidden)] if hidden else words


def hits(t: CompiledTimeline, words: dict[str, list[WordTiming]], indexes: dict[str, SourceIndex]) -> list[Hit]:
    rows: list[Hit] = []
    for src, index in sorted(indexes.items()):
        intervals = kept(t, src)
        transcript = sorted(visible_words(t, src, words.get(src, [])), key=lambda w: w.start_s + w.end_s)
        midpoints = [(w.start_s + w.end_s) / 2 for w in transcript]
        edges = [(p, s.id, i + j) for i, s in enumerate(t.shots) if s.source == src for j, p in enumerate((s.start_s, s.end_s))]
        for ev in sorted(index.events, key=lambda e: (e.start, e.end, e.kind)):
            pct = fraction(intervals, ev.start, ev.end)
            state = "unused" if not pct else "used" if pct >= 1 - 1e-9 else "partial"
            nearest = sorted(edges, key=lambda edge, e=ev: max(0.0, e.start - edge[0], edge[0] - e.end))
            join = next((f"j{i}" for _, _, i in nearest if 0 < i < len(t.shots)), None)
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
                    nearest[0][1] if nearest else None,
                    join,
                    context,
                )
            )
    return rows
