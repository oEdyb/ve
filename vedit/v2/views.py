from argparse import Namespace
from pathlib import Path

import msgspec

from . import comments, inspect
from .core.comments import Comment
from .core.map import timeline_map
from .core.ops import ARITY, FIELDS
from .core.schema import Refused
from .core.timeline import CompiledTimeline, WordTiming
from .signals import analyze_timeline


def span(t: CompiledTimeline, value: str) -> tuple[float, float]:
    a, _, b = value.partition("-")
    start = inspect.frame(t, a) / t.fps
    end = inspect.frame(t, b) / t.fps if b else start + 2
    if start >= end:
        raise Refused("Empty span", "ve look span 0s-2s")
    return start, end


def show(t: CompiledTimeline, args: Namespace, words: dict[str, list[WordTiming]], root: Path) -> dict[str, object]:
    d = t.doc
    lo, hi = span(t, args.span) if args.span else (0, float("inf"))
    limit = max(0, min(100 if args.limit is None else args.limit, 500))
    pins = [
        dict(op=o.name, id=o.id, from_f=a, to_f=b, **({"by": o.by} if o.by else {}))
        for o, a, b in t.pins
        if a < hi * t.fps and b > lo * t.fps
    ]
    shots = [s for s in t.shots if s.start_frame < hi * t.fps and s.end_frame > lo * t.fps]
    match args.mode:
        case "map":
            return timeline_map(t, limit, analyze_timeline(t, root))
        case "schema":
            return dict(
                operations=list(ARITY) + list(FIELDS),
                examples=[
                    "keep c0@1s c0@2s speed=1.5",
                    "edge k1 end c0@f30",
                    "drop k1",
                    "move k2 0",
                    "text 1s 'Hello'",
                    "remove t1",
                    "version alt",
                    "accept SHORT_SHOT k1",
                ],
                track_syntax="OP PIN_OR_CUT VALUE...",
                pins="c0.0 c0.0< c0.0> c0.0-c0.1 L1 f30 1s c0@1s",
            )
        case "words":
            rows = [
                dict(pin=f"{s.source}.{i}", word=w, at_s=at)
                for s in shots
                for i, w in enumerate(words.get(s.source, []))
                if s.start_s <= w.start_s < s.end_s and lo <= (at := s.start_frame / t.fps + (w.start_s - s.start_s) / s.speed) < hi
            ]
            return dict(words=rows[:limit], total=len(rows), truncated=len(rows) > limit)
        case "cuts":
            cuts = [c for c in d.cuts if not args.span or any(s.id == c.id for s in shots)]
            return dict(cuts=cuts[:limit], shots=shots[:limit], total=len(cuts), truncated=len(cuts) > limit)
        case "tracks":
            items = [
                o
                for field in sorted(set(FIELDS.values()))
                for o in getattr(d.tracks, field)
                if not args.span or any(p["id"] == o.id for p in pins)
            ]
            return dict(
                tracks=items[:limit],
                pins=pins[:limit],
                assets=dict(list(d.assets.items())[:limit]),
                total=len(items),
                truncated=len(items) > limit,
            )
        case "findings":
            return dict(findings=t.findings[:limit], total=len(t.findings), truncated=len(t.findings) > limit)
        case "at":
            if not args.target:
                raise Refused("Missing target", "ve show at 1s")
            f = inspect.frame(t, args.target)
            return dict(
                frame=f,
                shots=[s for s in shots if s.start_frame <= f < s.end_frame],
                active=[dict(op=o.name, id=o.id, from_f=a, to_f=b) for o, a, b in t.pins if a <= f < b][:limit],
            )
        case _:
            return dict(
                comments_open=comments.open_count(root),
                sources=dict(list(d.sources.items())[:limit]),
                sources_total=len(d.sources),
                preset=d.preset,
                canvas=d.canvas,
                over={k: v for k, v in d.over.items() if k != "script"},
                script_lines=len(msgspec.convert(d.over.get("script", []), type=list[str])),
                frames=t.frames,
                cuts=len(t.shots),
                versions=list(d.versions)[:limit],
                versions_total=len(d.versions),
            )


def inspect_view(t: CompiledTimeline, args: Namespace, folder: Path, comment: Comment | None = None) -> dict[str, object]:
    if args.mode == "storyboard":
        return dict(path=str(inspect.storyboard(t, folder)))
    if args.mode == "joins":
        joins = inspect.listen_joins(t, folder)
        return dict(joins=joins[:100], total=len(joins), truncated=len(joins) > 100, reel=str(folder / "joins-reel.wav"))
    target = args.target
    if not target:
        raise Refused("Missing target", "ve look at 1s")
    if args.verb == "listen":
        return inspect.listen_at(t, *span(t, target), folder)
    if args.mode == "at":
        if comment is not None:
            return inspect.look_comment(t, comment, folder)
        out = inspect.look_at(t, target, folder)
    elif args.mode in ("strip", "join"):
        out = (inspect.look_join if args.mode == "join" else inspect.look_strip)(
            t, "j" + target if args.mode == "join" and target.isdigit() else target, folder
        )
    else:
        out = {"wave": inspect.look_wave, "clip": inspect.look_clip, "span": inspect.look_span}[args.mode](t, *span(t, target), folder)
    return dict(path=str(out))
