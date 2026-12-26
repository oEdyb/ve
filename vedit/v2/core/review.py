"""Read-only section projections. Never serialize complete tracks or comment attachments."""

from bisect import bisect_right
from collections.abc import Iterable, Iterator, Sequence
from functools import cached_property

import msgspec

from .comments import Comment, position
from .flow import Words, midpoint
from .index import (
    Hit,
    IndexEvent,
    Interval,
    SourceIndex,
    allowed_event,
    fraction,
    hits,
    kept,
    omitted,
    overlap_index,
    overlaps,
    raw_pin,
    visible_words,
)
from .ops import CUT_ID, CUT_RANGE, split_range
from .schema import Beat, Refused, ReviewSpan, Section
from .timeline import CompiledTimeline, beat_interval, beat_status, resolve
from .word_windows import Window, word_windows


def section_span(t: CompiledTimeline, token: str, words: Words) -> tuple[int, int] | None:
    try:
        if CUT_ID.fullmatch(token):
            a = b = token
        elif m := CUT_RANGE.fullmatch(token):
            a, b = m[1], m[2]
            if resolve(t, a, words) > resolve(t, b, words):
                return None
        else:
            a, b = split_range(token)
        lo, hi = max(0, resolve(t, a, words)), min(t.frames, resolve(t, b, words, True))
        return (lo, hi) if lo < hi else None
    except Refused:
        return None


def section_frames(t: CompiledTimeline, name: str, words: Words) -> list[tuple[int, int]]:
    section = next((x for x in t.doc.sections if x.name == name), None)
    if not section:
        raise Refused("Unknown section", "ve show sections")
    return _frames(t, section, words)


def _frames(t: CompiledTimeline, section: Section, words: Words) -> list[tuple[int, int]]:
    frames = [span for token in section.spans if (span := section_span(t, token, words))]
    merged: list[tuple[int, int]] = []
    for lo, hi in sorted(frames):
        if merged and merged[-1][1] >= lo:
            merged[-1] = (merged[-1][0], max(hi, merged[-1][1]))
        else:
            merged.append((lo, hi))
    return merged


def same_take(t: CompiledTimeline, left: str, right: str) -> bool:
    a, b = t.doc.sources[left], t.doc.sources[right]
    return a.id == b.id or bool(a.group and a.group == b.group) or a.id.startswith(b.id + ".") or b.id.startswith(a.id + ".")


def permitted_events(events: Iterable[IndexEvent], restrictions: Iterable[ReviewSpan]) -> Iterator[IndexEvent]:
    groups: dict[tuple[str, ...], list[Interval]] = {}
    for r in restrictions:
        groups.setdefault(r.roles, []).append((r.start_s, r.end_s))
    indexes = [(roles, overlap_index(spans)) for roles, spans in groups.items()]
    for e in events:
        if all(allowed_event(e, roles) for roles, spans in indexes if overlaps(e.start, e.end, spans)):
            yield e


def visible_indexes(t: CompiledTimeline, indexes: dict[str, SourceIndex]) -> dict[str, SourceIndex]:
    restrictions = [r for x in t.doc.sections for r in x.sources if r.roles]
    result: dict[str, SourceIndex] = {}
    for src, idx in indexes.items():
        relevant = [r for r in restrictions if same_take(t, r.source, src)] if idx.events else []
        result[src] = msgspec.structs.replace(idx, events=tuple(permitted_events(idx.events, relevant))) if relevant else idx
    return result


def visible_hits(t: CompiledTimeline, words: Words, indexes: dict[str, SourceIndex]) -> list[Hit]:
    return hits(t, words, visible_indexes(t, indexes))


def speech(r: ReviewSpan, window: Window, intervals: list[Interval]) -> list[str]:
    lines: list[str] = []
    last = None
    for _, w in window(r.source, r.start_s, r.end_s):
        at = midpoint(w)
        sign = "+" if fraction(intervals, at, at) else "-"
        group = (sign, int((at - r.start_s) // 6))
        if group != last:
            lines.append(f"{sign} {at:.2f}s")
            last = group
        lines[-1] += " " + w.text
    return lines


def tracks_for(t: CompiledTimeline, r: ReviewSpan) -> tuple[list[dict[str, str]], list[str]]:
    tracks = [s for s in t.doc.sources.values() if same_take(t, r.source, s.id)]
    restricted = [span.roles for x in t.doc.sections for span in x.sources if same_take(t, span.source, r.source) and span.roles]
    hidden = [s for s in tracks if any(s.role not in roles for roles in restricted)]
    return (
        [dict(role=s.role, path=s.path) for s in tracks if s not in hidden and all(s.path != h.path for h in hidden)],
        sorted({s.role for s in hidden}),
    )


def ranked(rows: list[Hit]) -> list[Hit]:
    return sorted(
        (e for e in rows if e.status == "unused"), key=lambda e: (e.kind not in ("subtitle", "reaction", "reversal"), -e.confidence)
    )


class BeatPlace(msgspec.Struct, frozen=True):
    beat: Beat
    interval: tuple[str, float, float] | None
    frame: int | None


def beat_places(t: CompiledTimeline, words: Words) -> list[BeatPlace]:
    places: list[BeatPlace] = []
    for beat in t.doc.beats:
        try:
            frame = resolve(t, beat.target, words)
        except (ValueError, KeyError, IndexError):
            frame = None
        places.append(BeatPlace(beat, beat_interval(t, beat.target, words), frame))
    return places


def _comment_frames(t: CompiledTimeline, comments: Sequence[Comment]) -> list[tuple[Comment, int]]:
    located: list[tuple[Comment, int]] = []
    for c in comments:
        frame, _, _, stale = position(c, t)
        if c.status == "open" and not stale:
            located.append((c, frame))
    return located


class _FindingIndex:
    def __init__(self, t: CompiledTimeline):
        self.findings = t.findings

    @cached_property
    def exact(self) -> dict[str, list[int]]:
        positions: dict[str, list[int]] = {}
        for i, finding in enumerate(self.findings):
            positions.setdefault(finding.at, []).append(i)
        return positions

    @cached_property
    def supported(self) -> bool:
        # Saved addresses can nest without limit. Bound both prefix storage and
        # the number of times one finding can be visited through its ancestors.
        return all(f.at.count(":") <= 4 for f in self.findings)

    @cached_property
    def children(self) -> dict[str, list[int]]:
        owners: dict[str, list[int]] = {}
        for at, positions in self.exact.items():
            end = at.find(":")
            while end >= 0:
                owners.setdefault(at[:end], []).extend(positions)
                end = at.find(":", end + 1)
        return owners

    def count(self, cuts: set[str], joins: set[str], beats: list[str]) -> int:
        # Deduplicate multiple matches, but keep identical findings at different positions.
        positions = {i for key in cuts | joins | set(beats) for i in self.exact.get(key, ())}
        if self.children:
            for cut in cuts:
                positions.update(self.children.get(cut, ()))
        return len(positions)


def _review(
    t: CompiledTimeline,
    x: Section,
    frames: list[tuple[int, int]],
    words: Words,
    events: list[Hit],
    comments: Sequence[tuple[Comment, int]],
    full: bool,
    limit: int,
    status: dict[str, bool],
    places: list[BeatPlace],
    summary: bool = False,
    finding_index: _FindingIndex | None = None,
) -> dict[str, object]:
    cuts: list[str] = []
    last = -1
    joins: set[str] = set()
    for a, b in frames:
        first = bisect_right(t.shots, a, key=lambda shot: shot.end_frame)
        for i in range(max(first, last + 1), len(t.shots)):
            start = t.shots[i].start_frame
            if start >= b:
                break
            cuts.append(t.shots[i].id)
            last = i
            if i and a < start:
                joins.add(f"j{i}")
    ids = set(cuts)
    notes: list[dict[str, object]] = []
    for c, frame in comments:
        if any(a <= frame < b for a, b in frames):
            notes.append(dict(id=c.id, text=c.text, frame=frame))
    selected: list[str] = []
    for place in places:
        if place.interval:
            src, start, end = place.interval
            if any(r.source == src and start < r.end_s and (end > r.start_s or start == r.start_s) for r in x.sources):
                selected.append(place.beat.id)
                continue
        frame = place.frame
        if frame is not None and any(a <= frame < b for a, b in frames):
            selected.append(place.beat.id)
    lost = [bid for bid in selected if not status[bid]]
    # A single section or a broad span is cheaper to scan directly.
    if not summary or finding_index is None or len(ids) >= len(t.findings) or not finding_index.supported:
        named = joins | ids | set(selected)
        findings = [f for f in t.findings if f.at in named or any(c == ":" and f.at[:i] in ids for i, c in enumerate(f.at))]
        issue_count = len(findings)
    else:
        findings = []
        issue_count = finding_index.count(ids, joins, selected)
    result: dict[str, object] = dict(
        name=x.name,
        title=x.title,
        promise=x.promise,
        duration_s=sum(b - a for a, b in frames) / t.fps,
        cuts=len(cuts),
        beats=dict(total=len(selected), kept=len(selected) - len(lost), lost=len(lost)),
        issue_count=issue_count,
        open_comments=len(notes),
    )
    if summary:
        return result
    decisions: list[dict[str, object]] = []
    for code in ("BEAT_LOST", "PAYOFF_WITHOUT_SETUP", "CAM_DROPPED", "MUTED_SPEECH", "BROKEN_THOUGHT"):
        for finding in findings:
            if finding.code == code:
                fix = finding.fix
                decisions.append(dict(code=code, at=finding.at, text=finding.msg, op=fix if fix.startswith("ve ") else f've do "{fix}"'))
    sources: list[dict[str, object]] = []
    continuations: list[dict[str, object]] = []
    keys = {r.source for r in x.sources}
    window = word_windows({key: visible_words(t, key, words.get(key, [])) for key in keys}, midpoint)
    kept_by_source = {key: kept(t, key) for key in keys}
    for r in x.sources:
        intervals = kept_by_source[r.source]
        gaps = omitted(intervals, r.start_s, r.end_s)
        tracks, hidden = tracks_for(t, r)
        row: dict[str, object] = dict(
            source=r.source,
            start_s=r.start_s,
            end_s=r.end_s,
            roles=r.roles,
            tracks=tracks,
            redacted_roles=hidden,
            omitted=[dict(start_s=a, end_s=b) for a, b in gaps],
        )
        if full:
            row["transcript"] = speech(r, window, intervals)
        sources.append(row)
        for a, b in gaps:
            if next(window(r.source, a, b), None) is not None:
                continuations.append(dict(code="OMITTED_CONTINUATION", op=f've do "keep {raw_pin(r.source, a, b)}"'))
    for e in events:
        decisions.append(dict(code="UNUSED_INDEX", kind=e.kind, text=e.text, pin=e.pin, op=f've do "keep {e.pin}"'))
    result.update(
        rev=t.doc.rev,
        cuts=cuts,
        comments=notes,
        join_issues=[f for f in findings if f.at in joins],
        sources=sources,
        decisions=(decisions + continuations)[:limit],
    )
    return result


def _section_indexes(section: Section, indexes: dict[str, SourceIndex]) -> dict[str, SourceIndex]:
    spans: dict[str, list[Interval]] = {}
    for r in section.sources:
        if r.source in indexes:
            spans.setdefault(r.source, []).append((r.start_s, r.end_s))

    selected: dict[str, SourceIndex] = {}
    for src, ranges in spans.items():
        # One span must contain the entire event. Keep the furthest end among
        # spans starting by the event, without joining adjacent spans.
        starts: list[float] = []
        ends: list[float] = []
        for start, end in sorted(ranges):
            starts.append(start)
            ends.append(max(ends[-1], end) if ends else end)
        index = indexes[src]
        events = tuple(
            e
            for e in index.events
            if e.kind in ("subtitle", "reversal", "reaction") and (count := bisect_right(starts, e.start)) and e.end <= ends[count - 1]
        )
        if events:
            selected[src] = msgspec.structs.replace(index, events=events)
    return selected


def review_section(
    t: CompiledTimeline,
    name: str,
    words: Words,
    indexes: dict[str, SourceIndex],
    open_comments: Sequence[Comment],
    *,
    full: bool = False,
    limit: int = 5,
) -> dict[str, object]:
    for x in t.doc.sections:
        if x.name == name:
            return _review(
                t,
                x,
                _frames(t, x, words),
                words,
                ranked(visible_hits(t, words, _section_indexes(x, indexes))),
                _comment_frames(t, open_comments),
                full,
                limit,
                beat_status(t, words),
                beat_places(t, words),
            )
    raise Refused("Unknown section", "ve show sections")


def digest(
    t: CompiledTimeline, words: Words, indexes: dict[str, SourceIndex], open_comments: Sequence[Comment], *, limit: int = 20
) -> dict[str, object]:
    status, places = beat_status(t, words), beat_places(t, words)
    comments = _comment_frames(t, open_comments) if t.doc.sections else []
    finding_index = _FindingIndex(t) if len(t.doc.sections) > 1 and t.findings else None
    first_by_name = {x.name: x for x in reversed(t.doc.sections)}
    return dict(
        rev=t.doc.rev,
        duration_s=t.frames / t.fps,
        cuts=len(t.shots),
        sections=[
            _review(t, x, _frames(t, first_by_name[x.name], words), words, [], comments, False, limit, status, places, True, finding_index)
            for x in t.doc.sections
        ],
        findings=[
            f for f in t.findings if f.code in ("BEAT_LOST", "PAYOFF_WITHOUT_SETUP", "CAM_DROPPED", "BROKEN_THOUGHT", "MUTED_SPEECH")
        ][:limit],
        unused=ranked(visible_hits(t, words, indexes))[:limit],
        coverage=dict(words=sorted(words), indexes=sorted(indexes), sources=sorted(t.doc.sources)),
    )
