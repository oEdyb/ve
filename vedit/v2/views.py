import hashlib
import math
import re
from argparse import Namespace
from bisect import bisect_right
from collections.abc import Iterator
from io import BytesIO
from pathlib import Path

import msgspec

from vedit import media

from . import comments
from .core.comments import Comment
from .core.flow import analyze_joins, issues, join_data
from .core.index import hits_in_span
from .core.map import timeline_map
from .core.ops import ARITY, FIELDS, LAYOUTS, OP_USAGE, duration, options, versioned
from .core.review import visible_hits
from .core.schema import Finding, ProjectDoc, Refused, SourceTrack
from .core.timeline import CompiledTimeline, Shot, WordTiming, beat_status, compile_timeline, screen_plate, segments, source_mix
from .core.unused import filter_duration, phrase_tokens, search_unused, source_range, target_gaps, unused_gaps
from .core.word_windows import word_windows
from .ingest import read_indexes, read_words
from .store import atomic, load

MAP_BUDGET_S = 10.0


def covers_inset(root: Path, path: Path, layout: str, w: int, h: int, cue: float) -> bool:
    from PIL import Image

    from .render import inset_box

    if not path.is_file() or path.suffix.lower() in (".html", ".htm"):
        return False
    stat = path.stat()
    key = hashlib.sha256(msgspec.json.encode((str(path.resolve()), stat.st_size, stat.st_mtime_ns, layout, w, h, cue))).hexdigest()
    cached = root / ".ve/cache" / f"inset-{key}.json"
    try:
        return msgspec.json.decode(cached.read_bytes(), type=bool)
    except (OSError, msgspec.DecodeError):
        pass
    try:
        source: Path | BytesIO = path
        if path.suffix.lower() not in (".png", ".jpg", ".jpeg", ".webp"):
            source = BytesIO(
                media.run(
                    [
                        "ffmpeg",
                        "-v",
                        "error",
                        "-ss",
                        str(cue),
                        "-i",
                        path,
                        "-frames:v",
                        "1",
                        "-pix_fmt",
                        "rgba",
                        "-c:v",
                        "png",
                        "-f",
                        "image2pipe",
                        "-",
                    ],
                    nice=True,
                ).stdout
            )
        with Image.open(source) as image:
            height = max(2, round(image.height * w / image.width / 2) * 2)
            alpha = image.convert("RGBA").getchannel("A").resize((w, height))
    except (OSError, media.ToolFailed):
        return False
    x, y, iw, ih = inset_box(w, h, layout)
    y -= (h - height) // 2
    histogram = alpha.crop((x, y, x + iw, y + ih)).histogram()
    covered = sum(histogram[128:]) * 2 >= iw * ih
    atomic(cached, covered)
    return covered


def _inset_spans(t: CompiledTimeline, start: int, stop: int) -> Iterator[tuple[Shot, float, float, str]]:
    for shot, left, right, active in segments(t, start, stop):
        layout = next((x.args[1] for x in reversed(active) if x.name in ("layout", "cam")), str(t.doc.over.get("layout")))
        if layout.startswith("inset"):
            yield shot, left, right, layout


def camera_findings(t: CompiledTimeline, root: Path) -> tuple[Finding, ...]:
    found: list[Finding] = []
    canvas = t.doc.canvas
    accepted = {a.at for a in t.doc.accepted if a.code == "CAM_COVERED"}
    plates = [pin for pin in t.pins if pin[0].name == "place" and pin[0].id not in accepted and not screen_plate(pin[0])]
    if not plates:
        return ()

    # Foreground plates clip a segment but never split it. Keep every renderer
    # boundary (including zoom and screen plates), even for unchanged layouts.
    # Sparse timelines (1,500 cuts with per-cut layouts) broke even around
    # 48 plates. Below that, scan lazily to avoid indexing long unused gaps.
    spans = None
    if len(plates) > 48:
        spans = list(_inset_spans(t, min(lo for _, lo, _ in plates), max(hi for _, _, hi in plates)))

    def overlapping(lo: int, hi: int) -> Iterator[tuple[Shot, float, float, str]]:
        if lo >= hi:
            return
        if spans is None:
            yield from _inset_spans(t, lo, hi)
            return
        first = bisect_right(spans, lo, key=lambda span: span[2])
        for i in range(first, len(spans)):
            shot, left, right, layout = spans[i]
            if left >= hi:
                break
            yield shot, max(lo, left), min(hi, right), layout

    for op, lo, hi in plates:
        name = op.args[1]
        path = root / (t.doc.assets[name].path if name in t.doc.assets else name)
        cue = duration(options(op.args).get("cue", "0s"), zero=True)
        for shot, a, b, layout in overlapping(lo, hi):
            cam = next((s for s in t.tracks(shot) if s.role == "camera" and s.width and s.height), None)
            if not cam or shot.source_at(a, t.fps) >= cam.offset_s + cam.duration_s or shot.source_at(b, t.fps) <= cam.offset_s:
                continue
            if covers_inset(root, path, layout, canvas.width, canvas.height, cue):
                found.append(
                    Finding(
                        "CAM_COVERED",
                        "advisory",
                        op.id,
                        "Foreground plate covers active webcam inset",
                        f'Use depth=screen on {op.id} or ve do "accept CAM_COVERED {op.id}"',
                    )
                )
                break
    return tuple(found)


def missing_files(t: CompiledTimeline, root: Path | None = None) -> list[Finding]:
    base = root or Path.cwd()
    doc = t.doc
    found = [
        Finding("MISSING_SOURCE", "hard", s.id, s.media, "ve show status") for s in doc.sources.values() if not (base / s.media).is_file()
    ]
    for op, _, _ in t.pins:
        if op.name not in ("place", "music", "sfx"):
            continue
        ref = op.args[1]
        raw = doc.assets[ref].path if ref in doc.assets else ref
        if op.name == "place" and raw.lower().endswith((".html", ".htm")):
            continue
        if not (base / raw).is_file():
            found.append(Finding("MISSING_ASSET", "hard", op.id, f"Missing file: {raw}", f've do "remove {op.id}"'))
    return found


def span_frames(t: CompiledTimeline, value: str) -> tuple[int, int]:
    from . import inspect

    a, _, b = value.partition("-")
    start = inspect.frame(t, a)
    end = next((s.end_frame for s in t.shots if s.id == (b or a)), None)
    if end is None:
        end = inspect.frame(t, b) if b else start + round(2 * t.fps)
    if start >= end:
        raise Refused("Empty span", "ve look span 0s-2s")
    return start, end


def span(t: CompiledTimeline, value: str) -> tuple[float, float]:
    start, end = span_frames(t, value)
    return start / t.fps, end / t.fps


def _summary(s: SourceTrack) -> dict[str, object]:
    return dict(
        role=s.role,
        dur_s=round(s.duration_s, 2),
        res=f"{s.width}x{s.height}@{round(s.fps_num / s.fps_den, 2):g}" if s.width else None,
        words=bool(s.words_path),
        **({"group": s.group} if s.group else {}),
    )


def _words(kept: list[tuple[Shot, int, WordTiming, float]], search: str | None, limit: int) -> dict[str, object]:
    if search is None:
        rows = [dict(pin=f"{s.source}.{i}", word=w, at_s=at) for s, i, w, at in kept[:limit]]
        return dict(words=rows, total=len(kept), truncated=len(kept) > limit)
    query = phrase_tokens(search)
    if not query:
        raise Refused("Empty search phrase", "ve show words --search TEXT")
    tokens = [(token, j) for j, (_, _, w, _) in enumerate(kept) for token in phrase_tokens(w.text)]
    values = [token for token, _ in tokens]
    matches: list[dict[str, object]] = []
    total = 0
    for pos, (token, first) in enumerate(tokens):
        if token != query[0] or values[pos : pos + len(query)] != query:
            continue
        total += 1
        if total <= limit:
            last = tokens[pos + len(query) - 1][1]
            shot, i, _, at = kept[first]
            end, j, _, _ = kept[last]
            matches.append(
                dict(
                    pin=f"{shot.source}.{i}",
                    end_pin=f"{end.source}.{j}",
                    cut=shot.id,
                    at_s=at,
                    text=" ".join(w.text for _, _, w, _ in kept[first : last + 1]),
                )
            )
    return dict(words=matches, total=total, truncated=total > limit)


def show(t: CompiledTimeline, args: Namespace, words: dict[str, list[WordTiming]], root: Path) -> dict[str, object]:
    d = t.doc
    if args.mode == "sections":
        return dict(sections=d.sections)
    if args.mode == "beats":
        status = beat_status(t, words)
        return dict(
            beats=[
                dict(
                    id=b.id,
                    note=b.note,
                    target=b.target,
                    role=b.role,
                    after=b.after,
                    by=b.by,
                    retained=status[b.id],
                    setup_retained=status.get(b.after, False) if b.after else None,
                )
                for b in d.beats
            ]
        )
    if args.mode == "index":
        rows = visible_hits(t, words, read_indexes(d))
        if args.span:
            if "@" in args.span:
                src, a, b = source_range(t, args.span)
                rows = [e for e in rows if e.source == src and e.start < b and e.end > a]
            else:
                start, end = span_frames(t, args.span)
                rows = hits_in_span(t, rows, start, end)
        rows = [
            e
            for e in rows
            if (not args.source or e.source == args.source)
            and (not args.kind or e.kind == args.kind)
            and (not args.search or args.search.casefold() in e.text.casefold())
        ]
        unused = sum(e.status == "unused" for e in rows)
        if args.unused:
            rows = [e for e in rows if e.status == "unused"]
        cap = args.limit or 100
        return dict(events=rows[:cap], total=len(rows), unused_total=unused, truncated=len(rows) > cap)
    if args.mode == "unused":
        from .signals import cached_loud_peaks

        minimum = "2s" if args.min is None else args.min
        if not re.fullmatch(r"\d+(?:\.\d+)?s?", minimum) or not math.isfinite(float(minimum.removesuffix("s"))):
            raise Refused("Invalid minimum duration", "ve show unused --min 2s")
        limit = 20 if args.limit is None else args.limit
        if not 1 <= limit <= 200:
            raise Refused("Expected limit 1..200", "ve show unused --help")
        gaps = target_gaps(t, unused_gaps(t, 0)[0], args.target)
        eligible, below = filter_duration(gaps, float(minimum.removesuffix("s")))
        detail = len(eligible) == 1 and bool(args.target and ("@" in args.target or args.target.startswith("j")))
        rows = search_unused(eligible, words, args.search, phrases=detail, limit=limit)
        for row in rows[:limit]:
            row["peaks"] = cached_loud_peaks(root, d.sources[row["source"]], row["start_s"], row["end_s"], tracks=tuple(d.sources.values()))
        total_s = sum(r["end_s"] - r["start_s"] for r in rows)
        return dict(gaps=rows[:limit], total=len(rows), total_s=round(total_s, 6), below_min=below, truncated=len(rows) > limit)
    first, last = span_frames(t, args.span) if args.span else (0, t.frames)
    lo, hi = first / t.fps, last / t.fps
    limit = max(0, min(100 if args.limit is None else args.limit, 500))
    pins = [dict(op=o.name, id=o.id, from_f=a, to_f=b, **({"by": o.by} if o.by else {})) for o, a, b in t.pins if a < last and b > first]
    shots = [s for s in t.shots if s.start_frame < last and s.end_frame > first]
    match args.mode:
        case "map":
            from .signals import measure_timeline

            signals, done, total, failed, pending = measure_timeline(
                t, root, budget_s=None if args.wait else MAP_BUDGET_S, cache_only=args.quick
            )
            if done == total:
                return timeline_map(t, limit, signals)
            # Leave beats out until every curve is in. An empty list or failed curve would read as silence.
            out = timeline_map(t, limit)
            if failed:
                out["signals_failed"] = list(failed)
            if pending:
                out["signals_pending"] = dict(done=done, total=total)
            if pending and not args.wait:
                out["next"] = "ve show map --wait"
            return out
        case "schema":
            return dict(
                layouts=LAYOUTS,
                section='section intro k1-k3 title="Opening" promise="Why?" raw=c0@0s-60s:camera,microphone (repeat raw= for more spans)',
                beat='beat c0@1s-c0@3s "Answer" role=payoff after=b1',
                index="index c0 events.json attaches a v1 take_seconds manifest",
                tools=["ve tools [--search TEXT]", "ve run NAME --help", "ve run NAME key=value [--dry] [--alt NAME]"],
                review=[
                    "ve show cuts",
                    "ve show tracks",
                    "ve show comments",
                    "ve comment resolve n1",
                    "ve show unused j1 --min 0s",
                    "ve look source j1",
                    "ve listen join j1 --variants",
                    "ve listen at 0s-2s [--track microphone|system]",
                    "ve show joins --full",
                    "ve show joins --analyze",
                    "ve check --audio",
                    "ve run analyze [source=c0] [section=intro] [from_json=events.json] [frames=true] [max_frames=24]",
                    "ve show index --unused --kind subtitle",
                    "ve show sections",
                    "ve show beats",
                    "ve show digest",
                    "ve review section intro --full --pack",
                    "ve look compare A B [--at 0s,2s,5s | --span 0s-30s] [--count 6]",
                ],
                transition="transition jN|kL:kR dip or transition kN fade-in|fade-out [dur=0.4s] [color=black|white|#RRGGBB]",
                place="place PIN FILE [fade=IN[,OUT]] [depth=screen|front|behind] [cue=DURATION]",
                framing="layout PIN NAME zoom=2 fx=0.5 fy=0.5 mirror=on|off frames the webcam (mirror defaults on for insets). The zoom op frames the screen.",
                operations=list(dict.fromkeys((*ARITY, *FIELDS))),
                syntax=OP_USAGE,
                air="air CUT DURATION [soft=12ms] extends picture and system with microphone room tone.",
                mute="mute SPAN [dur=DURATION | to=PIN] [soft=12ms] [track=microphone|system|all] replaces audio with room tone.",
                audio_fx="audio-fx PIN_OR_CUT gain=XdB [track=all|microphone|system] [ramp=DURATION] [dur=DURATION | to=PIN] eases gain back to unity.",
                init="ve init role=PATH ... (screen=, camera=, mic=, system=, dialogue=). Each screen starts a take. --preset split pairs two unlabeled files.",
                music=OP_USAGE["music"] + ". Add a separate duck 0s track=music to lower music under voice.",
                duck=OP_USAGE["duck"] + " lowers system or music under voice. Defaults to system when present, otherwise music. Threshold defaults to -35dB for system and -45dB for music.",
                cam="cam PIN fullscreen [dur=DURATION] enlarges the screen recording. Use layout PIN camera for the webcam.",
                versions='ve do "version NAME", then ve do or ve run with --alt NAME. Finish with a separate ve do "promote NAME".',
                keep=OP_USAGE["keep"] + " appends by default. Also accepts keep c0@2s-4s. To trim an existing cut use edge k1 end c0@4s.",
                text=OP_USAGE["text"],
                edge=OP_USAGE["edge"],
                skip="skip CUT LAST_KEPT NEXT_KEPT retains both endpoint words and removes the middle.",
                examples=[
                    "place k1 plate.mp4 depth=screen cue=500ms",
                    "words c0 words.json",
                    "air k1 0.35s soft=15ms",
                    "mute c0.2 soft=12ms track=microphone",
                    "audio-fx k1 gain=-6dB track=system ramp=1.3s",
                    "duck 0s depth=-10dB release=350ms",
                    "keep c0@3s c0@5s after=k1",
                    "skip k1 c0@2s c0@3s",
                    "skip k1 c0.2> c0.5<",
                    "music k1 song.wav to=k2 cue=22.65s fade=2.5s,1.5s gain=-31dB",
                    "sfx 0s hit.wav dur=1s cue=0s fade=0.1s gain=-6",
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
        case "joins":
            from . import audio_analysis

            joins = analyze_joins(t, words)
            if args.target and not any(j.join == args.target for j in joins):
                raise Refused("Unknown join", "ve show joins --full")
            selected = [
                j
                for j, s in zip(joins, t.shots[1:], strict=True)
                if first <= s.start_frame < last and (not args.target or args.target == j.join)
            ]
            records, jumps = audio_analysis.analyze(t, words, root, args.analyze, {j.join for j in selected})
            flagged = [j for j in selected if j.urgent or issues(t, j) or j.join in jumps]
            visible = selected if args.full or args.target else flagged
            join_rows: list[dict[str, object]] = []
            for j in visible[:limit]:
                row = join_data(t, j, jumps.get(j.join))
                row["acoustic"] = records.get(j.join, "not_run")
                join_rows.append(row)
            return dict(
                joins=join_rows,
                sound_jumps=list(jumps.values()),
                clean_count=len(selected) - len(flagged),
                total=len(selected),
                truncated=len(visible) > limit,
            )
        case "words":
            window = word_windows(words, lambda w: w.start_s)
            kept = [
                (s, i, w, at)
                for s in shots
                for i, w in window(s.source, s.start_s, s.end_s)
                if lo <= (at := s.start_frame / t.fps + (w.start_s - s.start_s) / s.speed) < hi
            ]
            return _words(kept, args.search, limit)
        case "cuts":
            shot_ids = {s.id for s in shots} if args.span else None
            cuts = [c for c in d.cuts if shot_ids is None or c.id in shot_ids]
            return dict(cuts=cuts[:limit], shots=shots[:limit], total=len(cuts), truncated=len(cuts) > limit)
        case "tracks":
            pin_ids = {p["id"] for p in pins} if args.span else None
            items = [o for field in sorted(set(FIELDS.values())) for o in getattr(d.tracks, field) if pin_ids is None or o.id in pin_ids]
            return dict(
                tracks=items[:limit],
                pins=pins[:limit],
                assets=dict(list(d.assets.items())[:limit]),
                total=len(items),
                truncated=len(items) > limit,
            )
        case "findings":
            all_findings = (*t.findings, *missing_files(t, root))
            return dict(findings=all_findings[:limit], total=len(all_findings), truncated=len(all_findings) > limit)
        case "at":
            from . import inspect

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
                sources={key: s if args.full else _summary(s) for key, s in list(d.sources.items())[:limit]},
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


def _resolve_compare_side(root: Path, doc: ProjectDoc, spec: str) -> tuple[CompiledTimeline, str, dict[str, object]]:
    side_doc = doc
    side_alt: str | None = None
    if spec == "main":
        pass
    elif spec in doc.versions:
        side_alt = spec
    elif spec.startswith("rev:"):
        parts = spec.split(":")
        if len(parts) not in (2, 3) or not re.fullmatch(r"[1-9][0-9]*", parts[1]) or (len(parts) == 3 and not parts[2]):
            raise Refused(f"Invalid revision spec {spec}", "Use rev:N or rev:N:branch")
        rev = int(parts[1])
        if rev > doc.rev:
            raise Refused(f"Unavailable revision {rev}", "ve log")
        side_doc = doc if rev == doc.rev else load(root, rev)
        if side_doc.rev != rev:
            raise Refused(f"Unavailable revision {rev}", "ve log")
        if len(parts) == 3 and parts[2] != "main":
            side_alt = parts[2]
    elif spec.startswith("alt:"):
        name = spec[4:]
        if not name:
            raise Refused("Missing branch name after alt:", "ve show status")
        side_alt = None if name == "main" else name
    elif match := re.fullmatch(r"r([1-9][0-9]*)(?::(.+))?", spec):
        rev = int(match[1])
        if rev > doc.rev:
            raise Refused(f"Unavailable revision {rev}", "ve log")
        side_doc = doc if rev == doc.rev else load(root, rev)
        if side_doc.rev != rev:
            raise Refused(f"Unavailable revision {rev}", "ve log")
        if match[2] and match[2] != "main":
            side_alt = match[2]
    else:
        raise Refused(f"Unknown compare target {spec}", "Use main, branch name, or rN")

    resolved = versioned(side_doc, side_alt)
    compiled = compile_timeline(resolved, read_words(resolved))
    label_alt = side_alt or "main"
    label = f"{label_alt} (r{side_doc.rev})"
    meta: dict[str, object] = dict(
        spec=spec,
        label=label,
        rev=side_doc.rev,
        alt=side_alt,
        frames=compiled.frames,
        dur_s=round(compiled.frames / compiled.fps, 3),
    )
    return compiled, label, meta


def _parse_compare_time(token: str, left: CompiledTimeline, right: CompiledTimeline) -> float:
    from . import inspect

    bare = token[:-1] if token.endswith("s") else token
    try:
        value = float(bare)
    except ValueError:
        base = left if left.frames > 0 else right
        f = inspect.frame(base, token)
        if f < 0:
            raise Refused(f"Negative timestamp {token}", "ve look compare --help") from None
        return f / base.fps
    if not math.isfinite(value) or value < 0:
        raise Refused(f"Invalid timestamp {token}", "Use non-negative finite seconds like 0s,2.5s")
    return value


def _compare_span_seconds(left: CompiledTimeline, right: CompiledTimeline, value: str) -> tuple[float, float]:
    a, sep, b = value.partition("-")
    if sep:
        try:
            lo_s = float(a[:-1] if a.endswith("s") else a)
            hi_s = float(b[:-1] if b.endswith("s") else b)
        except ValueError:
            pass
        else:
            if not (math.isfinite(lo_s) and math.isfinite(hi_s)) or lo_s < 0 or hi_s <= lo_s:
                raise Refused("Empty or invalid span", "ve look compare A B --span 0s-2s")
            return lo_s, hi_s
    base = left if left.frames > 0 else right
    return span(base, value)


def _compare_timestamps(
    left: CompiledTimeline, right: CompiledTimeline, at: str | None, span_arg: str | None, count: int | None
) -> list[float]:
    if left.frames == 0 and right.frames == 0:
        raise Refused("Both timelines are empty", "ve show cuts")
    if at is not None:
        raw = [part.strip() for part in at.split(",") if part.strip()]
        if not 1 <= len(raw) <= 12:
            raise Refused("Expected 1..12 timestamps for --at", "ve look compare A B --at 0s,2s,5s")
        return [_parse_compare_time(token, left, right) for token in raw]

    n = 6 if count is None else count
    active_fps = [t.fps for t in (left, right) if t.frames > 0]
    step_end = 1.0 / min(active_fps)
    if span_arg is not None:
        lo_s, hi_s = _compare_span_seconds(left, right, span_arg)
        last_s = max(lo_s, hi_s - step_end)
    else:
        max_dur = max(left.frames / left.fps, right.frames / right.fps)
        lo_s = 0.0
        last_s = max(0.0, max_dur - step_end)

    if n == 1:
        return [(lo_s + last_s) / 2.0]
    step = (last_s - lo_s) / (n - 1)
    return [lo_s + i * step for i in range(n)]


def compare_view(root: Path, doc: ProjectDoc, args: Namespace, folder: Path) -> dict[str, object]:
    from . import inspect

    if args.other is None:
        left_spec = f"alt:{args.alt}" if args.alt else "main"
        right_spec = args.target
    else:
        left_spec, right_spec = args.target, args.other
    left_t, left_label, left_meta = _resolve_compare_side(root, doc, left_spec)
    right_t, right_label, right_meta = _resolve_compare_side(root, doc, right_spec)
    timestamps = _compare_timestamps(left_t, right_t, args.at, args.span, args.count)
    return inspect.look_compare(
        left_t,
        right_t,
        left_label,
        right_label,
        folder,
        timestamps_s=timestamps,
        left_meta=left_meta,
        right_meta=right_meta,
    )


def inspect_view(t: CompiledTimeline, args: Namespace, folder: Path, comment: Comment | None = None) -> dict[str, object]:
    from . import inspect

    if args.mode == "source":
        return inspect.look_source(t, args.target or "", folder)
    if args.mode == "storyboard":
        return dict(path=str(inspect.storyboard(t, folder)))
    if args.verb == "listen" and args.variants:
        if args.mode not in ("join", "joins"):
            raise Refused("Variants require a join", "ve listen join j1 --variants")
        return inspect.listen_variants(t, folder, args.target)
    if args.verb == "listen" and args.mode in ("join", "joins"):
        if args.mode == "join" and not args.target:
            raise Refused("Missing join", "ve listen join j1")
        return inspect.listen_joins(t, folder / "joins", args.target)
    target = args.target
    if not target:
        raise Refused("Missing target", "ve listen at 0s-1s" if args.verb == "listen" else "ve look at 1s")
    if args.verb == "listen":
        if args.track:
            from .core.audio import RATE, audio_plan

            solo = source_mix(t, args.track)
            start, end = span(t, target)
            if not any(s.window(round(start * RATE), round(end * RATE)) for s in audio_plan(solo)):
                raise Refused(f"No {args.track} track in {target}", "ve show status --full")
            result = inspect.listen_at(solo, start, end, folder / args.track)
            return dict(result, track=args.track, pre_duck=True)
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
