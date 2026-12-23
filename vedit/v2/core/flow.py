"""Transcript-only checks on the same sample windows used by the mixer."""

import hashlib
from bisect import bisect_left
from collections import Counter

import msgspec

from .audio import RATE, PlannedAudio, planned_audio, sample_for_source, source_time_at
from .schema import Finding
from .timeline import CompiledTimeline, Shot, WordTiming

Words = dict[str, list[WordTiming]]


def boundary(a: WordTiming, b: WordTiming) -> bool:
    gap = round(b.start_s - a.end_s, 6)
    text = a.text.rstrip(' ”"’')
    return gap >= 0.35 or text.endswith((".", "!", "?")) or (gap >= 0.22 and text.endswith((",", ";", ":")))


class Repair(msgspec.Struct, frozen=True):
    label: str
    ops: tuple[str, ...]


class JoinFlow(msgspec.Struct, frozen=True):
    join: str
    left: str
    right: str
    kept_left: str
    kept_right: str
    gap_s: float | None
    issue: str
    continues: str
    repairs: tuple[Repair, ...]
    tight: str = ""
    urgent: bool = False


def midpoint(w: WordTiming) -> float:
    return (w.start_s + w.end_s) / 2


def windows(t: CompiledTimeline, plans: tuple[PlannedAudio, ...]) -> dict[str, tuple[float, float]]:
    result = {s.id: (s.source_at(s.audio_start_s * t.fps, t.fps), s.source_at(s.audio_end_s * t.fps, t.fps)) for s in t.shots}
    for p in plans:
        span = p.span
        if span.src.role != "system":
            result[span.shot.id] = source_time_at(span, span.start), source_time_at(span, span.end)
    return result


def _edge(ws: list[WordTiming], edge: float, start: int, stop: int, out: bool, limit: int) -> tuple[str, int]:
    i = stop if out else start
    for k in (i - 1, i):
        if 0 <= k < len(ws) and ws[k].start_s + 0.03 <= edge + 1e-8 and edge <= ws[k].end_s - 0.03 + 1e-8:
            return f"mid-word: {ws[k].text}", k
    if start == stop or not 0 < i < len(ws) or i == limit:
        return "", i
    a, b = ws[i - 1 : i + 1]
    gap = round(b.start_s - a.end_s, 6)
    if boundary(a, b) or gap >= 0.25:
        return "", i
    if gap <= 0.14 and stop - start >= 2:
        x, y = (ws[i - 2], a) if out else (b, ws[i + 1])
        if boundary(x, y) or round(y.start_s - x.end_s, 6) >= 0.18:
            return f"stray {'pickup' if out else 'fragment'}: {(a if out else b).text}", i - 1 if out else i
    if out and gap <= 0.18 and (len(a.text.strip(",;:")) <= 7 or a.text.endswith((",", ";", ":"))):
        return f"mid-clause after {a.text}", i - 1
    return "", i


def analyze_joins(t: CompiledTimeline, words: Words) -> tuple[JoinFlow, ...]:
    return _analyze(t, words, windows(t, planned_audio(t)))


def _analyze(t: CompiledTimeline, words: Words, bounds: dict[str, tuple[float, float]]) -> tuple[JoinFlow, ...]:
    rows: list[JoinFlow] = []
    for i, (left_shot, r) in enumerate(zip(t.shots, t.shots[1:], strict=False), 1):
        a, b = bounds[left_shot.id]
        c, d = bounds[r.id]
        left, right = words.get(left_shot.source, []), words.get(r.source, [])
        x, y = bisect_left(left, a, key=midpoint), bisect_left(left, b, key=midpoint)
        u, v = bisect_left(right, c, key=midpoint), bisect_left(right, d, key=midpoint)
        gap = round(c - b, 5) if left_shot.source == r.source else None
        forward = gap is not None and gap >= 0
        limit = u if forward else len(left)
        urgent = False
        outgoing = incoming = preview = tight = ""
        repairs: list[Repair] = []

        def trim(end: float, shot: Shot = left_shot, offset: float = b - left_shot.end_s) -> str:
            return f"edge {shot.id} end {shot.source}@{round(end - offset, 6)}s"

        seamless = gap is not None and (
            abs(gap) <= 0.0001
            or (left_shot.end_s == r.start_s and left_shot.speed == r.speed and abs(gap) <= left_shot.speed * 0.5 / t.fps + 1 / RATE)
        )
        if not seamless:
            outgoing, k = _edge(left, b, x, y, True, limit)
            incoming, _ = _edge(right, c, u, v, False, y if forward else 0)
            if y < limit and left[y].start_s - left_shot.end_s <= 3:
                end = y + 1
                while end < limit and not boundary(left[end - 1], left[end]):
                    end += 1
                phrase = " ".join(w.text for w in left[y:end])
                delay = max(0, left[y].start_s - left_shot.end_s)
                urgent = delay <= 1.85 + 1e-8 and len(phrase.split()) >= 2
                preview = f'{delay:.1f}s later: "{phrase}"'
            if outgoing:
                end = k + 1
                while end < limit and not boundary(left[end - 1], left[end]):
                    end += 1
                src = t.doc.sources[left_shot.source]
                finish = left[end - 1].end_s
                if b < finish and finish - b + left_shot.end_s <= src.duration_s + src.offset_s and (not forward or finish <= c):
                    repairs.append(Repair("finish", (trim(finish),)))
                while k > x and not boundary(left[k - 1], left[k]) and left[k].start_s - left[k - 1].end_s < 0.18:
                    k -= 1
                if k > x and left[k - 1].end_s - a > left_shot.speed / t.fps:
                    repairs.append(Repair("back_out", (trim(left[k - 1].end_s),)))
            elif y > x and b - left[y - 1].end_s > 0.04:
                tight = trim(left[y - 1].end_s)
        rows.append(
            JoinFlow(
                f"j{i}",
                left_shot.id,
                r.id,
                " ".join(w.text for w in left[max(x, y - 6) : y]),
                " ".join(w.text for w in right[u : min(v, u + 6)]),
                gap,
                "; ".join(s for s in (outgoing, "incoming " + incoming if incoming else "") if s),
                preview,
                tuple(repairs),
                tight,
                urgent,
            )
        )
    return tuple(rows)


def flow_findings(t: CompiledTimeline, words: Words) -> list[Finding]:
    result: list[Finding] = []
    if not words:
        return result
    plans = planned_audio(t)
    for row in _analyze(t, words, windows(t, plans)):
        if row.issue:
            look = f"ve listen join {row.join} --variants"
            result.append(Finding("BROKEN_THOUGHT", "advisory", row.join, row.issue, row.repairs[0].ops[0] if row.repairs else look, look))
    seen: set[str] = set()
    for p in plans:
        span = p.span
        if span.src.role == "system":
            continue
        ws = words.get(span.shot.source, [])
        for e in p.effects:
            at = f"{span.shot.id}:{e.op.id}"
            if e.op.name != "mute" or at in seen:
                continue
            lo, hi = max(span.start, e.start), min(span.end, e.end)
            muted: list[str] = []
            first = bisect_left(ws, source_time_at(span, lo), key=lambda w: w.end_s)
            for i in range(first, len(ws)):
                w = ws[i]
                start = max(span.start, sample_for_source(span, w.start_s))
                if start >= hi:
                    break
                end = min(span.end, sample_for_source(span, w.end_s))
                overlap = min(end, hi) - max(start, lo)
                if overlap > 0 and (overlap >= 0.06 * RATE or overlap * 100 >= 35 * (end - start)):
                    muted.append(w.text)
            if muted:
                seen.add(at)
                result.append(Finding("MUTED_SPEECH", "advisory", at, "Muted: " + " ".join(muted), f"remove {e.op.id}"))
    return result


def finding_fingerprint(t: CompiledTimeline, f: Finding) -> str:
    key: tuple[object, ...]
    if f.at.startswith("j") and f.at[1:].isdigit() and 0 < int(f.at[1:]) < len(t.shots):
        i = int(f.at[1:])
        left_shot, r = t.shots[i - 1 : i + 1]
        key = (left_shot.id, left_shot.source, round(left_shot.end_s, 3), r.id, r.source, round(r.start_s, 3))
    elif f.code == "MUTED_SPEECH":
        for op, _, _ in t.pins:
            if op.name == "mute" and f.at.endswith(":" + op.id):
                for s in t.shots:
                    if f.at == f"{s.id}:{op.id}":
                        return digest((s.id, round(s.start_s, 3), round(s.end_s, 3), op.args))
        return ""
    else:
        return ""
    return digest(key)


def digest(key: tuple[object, ...]) -> str:
    return hashlib.sha256(msgspec.json.encode(key)).hexdigest()[:16]


def issues(t: CompiledTimeline, j: JoinFlow) -> list[Finding]:
    return [
        f
        for f in t.findings
        if (f.code == "BROKEN_THOUGHT" and f.at == j.join) or (f.code == "MUTED_SPEECH" and f.at.startswith((j.left + ":", j.right + ":")))
    ]


def join_data(t: CompiledTimeline, j: JoinFlow, acoustic_issue: Finding | None = None) -> dict[str, object]:
    findings = issues(t, j)
    if acoustic_issue:
        findings.append(acoustic_issue)
    repairs = list(j.repairs)
    repairs.extend(Repair("unmute", (f.fix,)) for f in findings if f.code == "MUTED_SPEECH")
    return dict(
        join=j.join,
        left=j.left,
        right=j.right,
        kept_left=j.kept_left,
        kept_right=j.kept_right,
        gap_s=j.gap_s,
        issue="; ".join(f.msg for f in findings),
        issues=[f.code for f in findings],
        messages=[f.msg for f in findings],
        repairs=[dict(label=r.label, ops=list(r.ops)) for r in repairs[:2]],
        continues=j.continues,
        hear=f"ve listen join {j.join} --variants",
    )


def flow_receipt(before: CompiledTimeline, after: CompiledTimeline, words: Words) -> list[dict[str, object]]:
    old_plans, new_plans = planned_audio(before), planned_audio(after)
    old, new = windows(before, old_plans), windows(after, new_plans)

    def holds(plans: tuple[PlannedAudio, ...]) -> dict[str, list[tuple[str, int, int]]]:
        # Use source-relative samples so shifting a whole cut doesn't change its mutes.
        result: dict[str, list[tuple[str, int, int]]] = {}
        for plan in plans:
            span = plan.span
            if span.src.role == "system":
                continue
            for effect in plan.effects:
                if effect.op.name == "mute":
                    result.setdefault(span.shot.id, []).append(
                        (effect.op.id, max(effect.start, span.start) - span.origin, min(effect.end, span.end) - span.origin)
                    )
        return result

    old_holds, new_holds = holds(old_plans), holds(new_plans)
    changed_holds = {key for key in old_holds.keys() | new_holds.keys() if old_holds.get(key) != new_holds.get(key)}
    previous = {(j.left, j.right): j for j in _analyze(before, words, old)}
    rows: list[dict[str, object]] = []

    def retained(t: CompiledTimeline, bounds: dict[str, tuple[float, float]]) -> dict[str, list[tuple[str, int]]]:
        result: dict[str, list[tuple[str, int]]] = {}
        for s in t.shots:
            ws = words.get(s.source, [])
            a, b = bounds[s.id]
            result[s.id] = [(s.source, k) for k in range(bisect_left(ws, a, key=midpoint), bisect_left(ws, b, key=midpoint))]
        return result

    was, now = retained(before, old), retained(after, new)

    def delta(a: dict[str, list[tuple[str, int]]], b: dict[str, list[tuple[str, int]]]) -> dict[str, list[str]]:
        remaining = Counter(w for items in b.values() for w in items)
        result: dict[str, list[str]] = {}
        for key, items in a.items():
            for word in items:
                if remaining[word]:
                    remaining[word] -= 1
                else:
                    result.setdefault(key, []).append(words[word[0]][word[1]].text)
        return result

    gained, lost = delta(now, was), delta(was, now)

    def add(data: dict[str, object], keys: tuple[str, ...], prior: list[Finding], current: list[Finding]) -> None:
        data.update(
            status="worse" if len(current) > len(prior) else "better" if len(current) < len(prior) else "changed",
            words_gained=[w for key in keys for w in gained.get(key, [])],
            words_lost=[w for key in keys for w in lost.get(key, [])],
        )
        rows.append(data)

    covered: set[str] = set()
    for j in _analyze(after, words, new):
        pair = (j.left, j.right)
        prev = previous.get(pair)
        prior = issues(before, prev) if prev else []
        current = issues(after, j)
        if not prev and j.left in old and j.right in old:
            # Only carry forward issues that still occur on a surviving edge.
            inherited = Counter(
                (f.code, f.msg)
                for other in previous.values()
                if other.left == j.left or other.right == j.right
                for f in issues(before, other)
            )
            prior = [f for f in current if inherited[(f.code, f.msg)]]
        if (
            prev
            and abs(old[j.left][1] - new[j.left][1]) < 1 / RATE
            and abs(old[j.right][0] - new[j.right][0]) < 1 / RATE
            and changed_holds.isdisjoint(pair)
            and [f.msg for f in prior] == [f.msg for f in current]
        ):
            continue
        add(join_data(after, j), pair, prior, current)
        covered.update(pair)

    def mutes(t: CompiledTimeline, key: str) -> list[Finding]:
        return [f for f in t.findings if f.code == "MUTED_SPEECH" and f.at.startswith(key + ":")]

    for key in dict.fromkeys((*new, *old)):
        if key in covered:
            continue
        prior, current = mutes(before, key), mutes(after, key)
        if old.get(key) != new.get(key) or prior != current or key in changed_holds:
            add(
                dict(
                    cut=key,
                    issues=[f.code for f in current],
                    messages=[f.msg for f in current],
                    repairs=[dict(label="unmute", ops=[f.fix]) for f in current[:2]],
                    continues="",
                    hear=f"ve listen at {key}" if key in new else "",
                ),
                (key,),
                prior,
                current,
            )
    return rows
