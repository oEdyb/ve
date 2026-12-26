from collections.abc import Sequence
from typing import TypedDict

from .timeline import CompiledTimeline


class Signals(TypedDict):
    bucket_s: float
    audio: list[float]
    motion: list[float]


def detect_beats(
    t: CompiledTimeline, audio: Sequence[float], motion: Sequence[float], bucket_s: float, limit: int = 30
) -> tuple[dict[str, list[dict[str, object]]], dict[str, int]]:
    duration = t.frames / t.fps
    visual = [
        (lo / t.fps, hi / t.fps) for op, lo, hi in t.pins if op.name in ("place", "text", "hook", "transition", "zoom", "cam", "layout")
    ]
    visual.sort()
    cursor = 0
    result: dict[str, list[dict[str, object]]] = {"emphasis_flat": [], "visual_spikes": [], "silence_dips": []}
    totals: dict[str, int] = {"emphasis_flat": 0, "visual_spikes": 0, "silence_dips": 0}
    lengths = {
        "emphasis_flat": min(len(audio), len(motion)),
        "visual_spikes": len(motion),
        "silence_dips": len(audio),
    }

    for name, spans in result.items():
        count = lengths[name]
        if not count:
            continue

        def boundary(i: int, n: int = count) -> float:
            return duration if i == n else min(duration, round(i * bucket_s, 8))

        start = 0
        for i in range(count + 1):
            if i < count:
                if name == "emphasis_flat":
                    active = audio[i] >= 0.65 and motion[i] <= 0.15
                    if active and cursor < len(visual):
                        left, right = boundary(i), boundary(i + 1)
                        # Buckets advance in time. The first unexpired pin starts earliest.
                        while cursor < len(visual) and visual[cursor][1] <= left:
                            cursor += 1
                        active = cursor == len(visual) or visual[cursor][0] >= right
                elif name == "visual_spikes":
                    active = motion[i] >= 0.70
                else:
                    active = audio[i] <= 0.08
                if active:
                    continue
            if start < i:
                left, right = boundary(start), boundary(i)
                if name != "silence_dips" or right - left >= 1:
                    totals[name] += 1
                    if len(spans) < limit:
                        row: dict[str, object] = dict(from_s=left, to_s=right)
                        if name == "silence_dips":
                            row["duration_s"] = round(right - left, 8)
                        else:
                            row["motion"] = max(motion[start:i])
                            if name == "emphasis_flat":
                                row["audio"] = max(audio[start:i])
                        spans.append(row)
            start = i + 1
    return result, totals


def timeline_map(t: CompiledTimeline, limit: int = 100, signals: Signals | None = None, include_signals: bool = False) -> dict[str, object]:
    duration = t.frames / t.fps
    step = round(15 * t.fps)
    windows: list[dict[str, object]] = []
    frames = t.frames
    total = (frames + step - 1) // step
    # Each cut belongs to the window where it starts, including an exact left edge.
    counts = [0] * min(total, limit)
    for shot in t.shots:
        index = shot.start_frame // step
        if 0 <= index < len(counts) and shot.start_frame < frames:
            counts[index] += 1
    visuals: list[list[str]] = [[] for _ in counts]
    zooms: list[list[str]] = [[] for _ in counts]
    music: list[list[str]] = [[] for _ in counts]
    spans: list[tuple[int, int]] = []
    visible_end = min(frames, len(counts) * step)
    for op, lo, hi in t.pins:
        if op.name == "music":
            buckets = music
        elif op.name == "zoom":
            buckets = zooms
            spans.append((lo, hi))
        elif op.name in ("layout", "cam"):
            buckets = visuals
            spans.extend(((lo, lo), (hi, hi)))
        elif op.name in ("place", "text", "hook", "transition"):
            buckets = visuals
            spans.append((lo, hi))
        else:
            continue
        # Keep document order within each visible window. Droughts cover the entire timeline.
        if lo >= visible_end or hi <= 0:
            continue
        i = lo // step if lo > 0 else 0
        stop = (hi + step - 1) // step if hi <= visible_end else len(counts)
        while i < stop:
            if len(buckets[i]) < 100:
                buckets[i].append(op.id)
            i += 1
    for index, count in enumerate(counts):
        a = index * step
        b = min(frames, a + step)
        windows.append(
            dict(
                from_s=a / t.fps,
                to_s=b / t.fps,
                cuts=count,
                visuals=visuals[index],
                zooms=zooms[index],
                music=music[index],
            )
        )
    cursor = 0
    droughts: list[dict[str, float]] = []
    for lo, hi in sorted(spans + [(t.frames, t.frames)]):
        if lo - cursor >= 8 * t.fps:
            droughts.append(dict(from_s=cursor / t.fps, to_s=lo / t.fps, duration_s=(lo - cursor) / t.fps))
        cursor = max(cursor, hi)
    result: dict[str, object] = dict(
        duration_s=duration,
        cuts=len(t.shots),
        cuts_per_min=len(t.shots) * 60 / duration if duration else 0,
        windows=windows,
        total=total,
        truncated=total > limit,
        visual_droughts=droughts[:limit],
        droughts_total=len(droughts),
    )
    if signals is not None:
        beats, beats_total = detect_beats(t, **signals, limit=limit)
        result.update(beats=beats, beats_total=beats_total, signals_bucket_s=signals["bucket_s"])
        if include_signals:
            result["signals"] = signals
    return result
