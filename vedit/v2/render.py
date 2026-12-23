import hashlib
from collections.abc import Callable
from fractions import Fraction
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from uuid import uuid4

import msgspec

from vedit import media
from vedit.v2.core.schema import BackendUnavailable, HardCheck

from . import klippt
from .cache import Cache
from .core.audio import RATE, audio_plan, sample_at
from .core.ops import focus, gain_db, options, zoom_follow
from .core.scene import FALLBACK, compile_scene, klippt_unsupported
from .core.schema import Op, Refused, SourceTrack
from .core.timeline import CompiledTimeline, Shot
from .layers import matte_for, picture, segments, soundtrack
from .probe import grid, probe
from .tools.builtin.cursor_zoom import samples


def _camera_crop(op: Op | None, inset: bool) -> str:
    opts = options(op.args) if op else {}
    flip = "hflip," if opts.get("mirror", "on" if inset else "off") == "on" else ""
    z = float(opts.get("zoom", "1"))
    if not op or z == 1:
        return flip
    fx, fy = focus(op)
    return (
        flip + f"crop=trunc(iw/{z}/2)*2:trunc(ih/{z}/2)*2:'max(0,min(iw-ow,trunc(iw*{fx}-ow/2)))':'max(0,min(ih-oh,trunc(ih*{fy}-oh/2)))',"
    )


def _inset(i: int, w: int, h: int, layout: str, filters: list[str]) -> tuple[int, int, str]:
    iw = max(2, round(w * 0.25 / 2) * 2)
    ih = max(2, min(h // 2, round(iw * 9 / 32)) * 2)
    gap = max(0, min(round(h * 20 / 1080), (w - iw) // 2, (h - ih) // 2)) * 2
    corner = layout.partition("-")[2] or "br"
    x = gap if corner.endswith("l") else (w - iw) // 2 * 2 - gap
    y = gap if corner.startswith("t") else (h - ih) // 2 * 2 - gap
    r = ih * 0.3
    dx, dy = (f"max(abs({a}+0.5-{n / 2})-{n / 2 - r},0)/{r}" for a, n in (("X", iw), ("Y", ih)))
    # One mask frame, looped. A fourth-power corner is the squircle; the distance in pixels gives a 1 px soft edge.
    mask = f"color=black:s={iw}x{ih}:r=1:d=1,format=gray,geq=lum='255*clip((1-pow(pow({dx},4)+pow({dy},4),0.25))*{r}+0.5,0,1)',loop=-1:1,setpts=N/TB[im{i}]"
    filters.append(mask)
    return iw, ih, f"[p{i}_1][im{i}]alphamerge=shortest=1[ia{i}];[p{i}_0][ia{i}]overlay={x}:{y}:shortest=1,format=yuv420p[v{i}]"


def _cursor_focus(screen: SourceTrack, start: float, duration: float) -> tuple[float, float]:
    try:
        points = [p for p in samples(Path(screen.path + ".cursor.json")) if start <= p[0] < start + duration]
    except Refused:
        points = []
    if not points:
        return 0.5, 0.5
    return median(p[1] for p in points), median(p[2] for p in points)


def render(
    t: CompiledTimeline,
    out: Path,
    proxy: bool = False,
    codec: str = "h264",
    backend: str = "auto",
    start: float | None = None,
    end: float | None = None,
    video_filter: str = "",
    *,
    project_dir: Path | None = None,
    on_chunks: Callable[[dict[str, int]], None] | None = None,
) -> Path:
    if backend == "klippt" and (reasons := klippt_unsupported(t)):
        raise BackendUnavailable(", ".join(reasons), FALLBACK)
    if any(f.sev == "hard" for f in t.findings):
        raise HardCheck("Timeline has hard findings", "ve show findings")
    if any(Path(p).resolve() == out.resolve() for s in t.doc.sources.values() for p in (s.path, s.media)):
        raise Refused("Would overwrite source", "ve render --out new.mp4")
    full = start is None and end is None and not video_filter
    start = 0 if start is None else start
    stop = min(t.frames, end if end is not None else t.frames)
    if start < 0 or stop <= start:
        raise Refused("Empty inspection range", "ve show cuts")
    audio_only = out.suffix == ".wav"
    still = out.suffix == ".png"
    partial_proxy = proxy and not full and project_dir is not None and not video_filter
    if backend == "klippt" or (backend == "auto" and not partial_proxy and klippt.available()):
        try:
            if video_filter or int(start) != start or int(stop) != stop:
                raise BackendUnavailable("FFmpeg filter or subframe range", FALLBACK)
            scene = compile_scene(t, proxy)
            kind = "still" if still else "audio" if audio_only else "video"
            interval = (int(start), int(start) + 1 if still else int(stop)) if still or start or stop != t.frames else None
            out.parent.mkdir(parents=True, exist_ok=True)
            for op, pin_start, pin_end in t.pins:
                if op.name == "zoom" and zoom_follow(op) == "cursor":
                    for shot in t.shots:
                        if shot.start_frame < pin_end and shot.end_frame > pin_start:
                            klippt.link_cursor(t.doc.sources[shot.source])
            klippt.render(
                scene,
                out,
                kind=kind,
                codec=codec,
                profile="proxy" if proxy else "master",
                frame_range=interval,
                audio=dict(normalize=False, even=False),
            )
            return out
        except (BackendUnavailable, Refused):
            if backend == "klippt":
                raise
    shots = tuple(s for s in t.shots if start <= s.start_frame and s.end_frame <= stop) if partial_proxy else ()
    aligned = bool(shots) and shots[0].start_frame == start and shots[-1].end_frame == stop
    if (full or aligned) and not still and not audio_only:
        root = project_dir or next((p.parent for p in out.parents if p.name == ".ve"), out.parent)
        counts = _chunked(t, out, root, proxy, codec) if full else _chunked(t, out, root, proxy, codec, shots=shots)
        if on_chunks:
            on_chunks(counts)
    else:
        for encoder in _encoders(codec) if not (still or audio_only) else [""]:
            try:
                _span(t, out, start, stop, proxy, encoder, video_filter)
                break
            except media.ToolFailed:
                if not encoder.endswith("_nvenc"):
                    raise
    return out


def _encoders(codec: str) -> list[str]:
    cpu = {"h264": "libx264", "hevc": "libx265", "av1": "libsvtav1"}[codec]
    return [codec + "_nvenc", cpu] if Path("/dev/nvidia0").exists() else [cpu]


def _size(t: CompiledTimeline, proxy: bool) -> tuple[int, int]:
    c = t.doc.canvas
    return (max(2, c.width // 4 * 2), max(2, c.height // 4 * 2)) if proxy else (c.width, c.height)


AddInput = Callable[[SourceTrack, float, float], int]


def _video_span(t: CompiledTimeline, start: float, stop: float, w: int, h: int, rate: str, filters: list[str], add: AddInput) -> None:
    parts: list[str] = []
    for i, (shot, a, b, active) in enumerate(segments(t, start, stop)):
        n = round(b - a)
        duration = (b - a) * shot.speed / t.fps
        at = shot.source_at(a, t.fps)
        sources = t.tracks(shot)
        screen = sources[0]
        cam = next((s for s in sources if s.role == "camera" and s.width > 0 and s.height > 0), None)
        framing = next((op for op in reversed(active) if op.name in ("layout", "cam")), None)
        layout = framing.args[1] if framing else str(t.doc.over.get("layout"))
        inset = cam is not None and layout.startswith("inset") and at < cam.offset_s + cam.duration_s and at + duration > cam.offset_s
        iw, ih, overlay = _inset(i, w, h, layout, filters) if inset else (0, 0, "")
        split = cam is not None and layout == "split"
        main = cam if cam and layout in ("camera", "full") else screen
        zoom = next((op for op in reversed(active) if op.name == "zoom"), None)
        crop = ""
        if zoom and (z := float(zoom.args[1])) > 1:
            fx, fy = _cursor_focus(screen, at - screen.offset_s, duration) if zoom_follow(zoom) == "cursor" else focus(zoom)
            crop = (
                f"crop=trunc(iw/{z}/2)*2:trunc(ih/{z}/2)*2:'max(0,min(iw-ow,trunc(iw*{fx}-ow/2)))':'max(0,min(ih-oh,trunc(ih*{fy}-oh/2)))',"
            )
        for j, src in enumerate([screen, cam] if (split or inset) and cam else [main]):
            width, height = (iw, ih) if inset and j else (w, h // 2 if split else h)
            pos = at - src.offset_s
            label = f"p{i}_{j}" if split or inset else f"v{i}"
            if src.width and pos < src.duration_s and pos + duration > 0:
                idx = add(src, pos, duration)
                fit = (
                    f"scale={width}:{height}:force_original_aspect_ratio=increase:force_divisible_by=2,crop={width}:{height}"
                    if split or (inset and j)
                    else f"scale={width}:{height}:force_original_aspect_ratio=decrease:force_divisible_by=2,pad={w}:{height}:(ow-iw)/2:(oh-ih)/2"
                )
                seg_crop = _camera_crop(framing, inset) if src is cam and not split else crop if src is screen else ""
                vf = f"[{idx}:v]setpts=(PTS-STARTPTS)/{shot.speed},fps={rate},{seg_crop}{fit},setsar=1,format=yuv420p,tpad=start={max(0, round(-pos * t.fps / shot.speed))}:stop_mode=clone:stop={n}"
            else:
                vf = f"color=black:s={w}x{height}:r={rate}"
            filters.append(f"{vf},trim=end_frame={n},setpts=PTS-STARTPTS[{label}]")
        if inset:
            filters.append(overlay)
        if split:
            filters.append(f"[p{i}_0][p{i}_1]vstack[v{i}]")
        parts.append(f"[v{i}]")
    filters.append("".join(parts) + f"concat=n={len(parts)}:v=1:a=0,settb=expr=1/({rate}),setpts=N[video]")


def _audio_master(t: CompiledTimeline, start: float, stop: float, filters: list[str], add: AddInput) -> int:
    c = t.doc.canvas
    first = sample_at(start, c.fps_num, c.fps_den)
    last = sample_at(stop, c.fps_num, c.fps_den)
    samples = last - first
    filters.append(f"anullsrc=r=48000:cl=stereo,atrim=end_sample={samples}[silence]")
    labels = ["[silence]"]
    for span in audio_plan(t):
        shot, src = span.shot, span.src
        window = span.window(first, last)
        if window is None:
            continue
        lo, hi, left, right = window
        begin = lo / RATE
        length = (hi - lo) * shot.speed / RATE
        idx = add(src, (lo - span.origin) * shot.speed / RATE, length)
        tempo = shot.speed
        chain: list[str] = []
        while tempo < 0.5:
            chain.append("atempo=0.5")
            tempo *= 2
        while tempo > 2:
            chain.append("atempo=2")
            tempo /= 2
        if tempo != 1:
            chain.append(f"atempo={tempo}")
        for op, pin_start, pin_end in t.pins:
            if op.name != "audio-fx":
                continue
            gain = gain_db(op)
            if op.args[0] == shot.id and not options(op.args[2:]):
                chain.append(f"volume={gain}dB")
            elif not any(s.id == op.args[0] and s.id != shot.id for s in t.shots):
                chain.append(f"volume={gain}dB:enable='gte(t,{pin_start / t.fps - begin})*lt(t,{pin_end / t.fps - begin})'")
        chain.extend([f"apad=whole_len={hi - lo}", f"atrim=end_sample={hi - lo}", "asetpts=N/SR/TB"])
        for kind, size, offset, blend in (
            ("in", span.fade_in, 0, span.incoming),
            ("out", span.fade_out, hi - lo - span.fade_out, span.outgoing),
        ):
            if size:
                chain.append(f"afade=t={kind}:ss={offset}:ns={size}" + (":curve=qsin" if blend else ""))
        chain.extend([f"atrim=start_sample={left - lo}:end_sample={right - lo}", "asetpts=N/SR/TB", f"adelay={left - first}S:all=1"])
        label = f"[m{idx}]"
        filters.append(
            f"[{idx}:a]aresample=48000,aformat=channel_layouts=stereo,asetpts=PTS-STARTPTS,atrim=duration={length},"
            + ",".join(chain)
            + label
        )
        labels.append(label)
    filters.append("".join(labels) + f"amix=inputs={len(labels)}:duration=first:normalize=0[audio]")
    return samples


def _span(
    t: CompiledTimeline, out: Path, start: float, stop: float, proxy: bool, encoder: str, video_filter: str = "", *, chunk: bool = False
) -> None:
    audio_only = out.suffix == ".wav"
    still = out.suffix == ".png"
    c = t.doc.canvas
    w, h = _size(t, proxy)
    rate = f"{c.fps_num}/{c.fps_den}"
    args: list[str | Path] = ["ffmpeg", "-v", "error", "-filter_complex_threads", "2"]
    filters: list[str] = []
    count = 0

    def add(src: SourceTrack, at: float, duration: float) -> int:
        nonlocal count
        args.extend(["-ss", str(max(0, at)), "-t", str(duration + 0.2), "-i", src.media])
        count += 1
        return count - 1

    v, audio = not audio_only, not still and not chunk
    if v:
        _video_span(t, start, stop, w, h, rate, filters, add)
    samples = _audio_master(t, start, stop, filters, add) if audio else 0
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(f"{uuid4()}{out.suffix}")
    graph = tmp.with_suffix(".filters")
    with TemporaryDirectory() as folder:
        try:
            if v:
                label, count = picture(t, start, stop, args, filters, count, Path(folder), w, h)
                filters.append(f"{label}settb=expr=1/({rate}),setpts=N" + ("," + video_filter if video_filter else "") + "[out]")
            mix = soundtrack(t, start, stop, args, filters, count) if audio else ""
            args += ["-/filter_complex", graph]
            if v:
                args += ["-map", "[out]"]
            if audio:
                filters.append(f"{mix}alimiter=limit=0.95:level=0:latency=1,apad=whole_len={samples},atrim=end_sample={samples}[master]")
                args += ["-map", "[master]"]
                if audio_only:
                    args += ["-ar", "48000", "-ac", "2", "-c:a", "pcm_s16le"]
            graph.write_text(";\n".join(filters))
            if still:
                args += ["-frames:v", "1"]
            elif not audio_only:
                hw = encoder.endswith("_nvenc")
                preset = "p2" if hw else "10" if encoder == "libsvtav1" else "veryfast"
                args += [
                    "-r",
                    rate,
                    "-pix_fmt",
                    "yuv420p",
                    "-c:v",
                    encoder,
                    "-preset",
                    preset,
                    "-cq" if hw else "-crf",
                    "23" if proxy else "17",
                ]
                if chunk:
                    args += ["-an", "-bf", "0", "-flags", "+cgop", "-video_track_timescale", str(c.fps_num)]
                    if encoder == "libx265":
                        args += ["-x265-params", "open-gop=0"]
                else:
                    args += ["-c:a", "aac", "-movflags", "+faststart"]
            media.run([*args, tmp], timeout=7200, nice=True)
            if chunk:
                video = next(v for v in probe(tmp).streams if v.codec_type == "video")
                if grid(tmp, video) != (stop - start, False) or Fraction(video.r_frame_rate) != Fraction(c.fps_num, c.fps_den):
                    raise media.ToolFailed("Invalid chunk frame grid")
            tmp.replace(out)
        finally:
            graph.unlink(missing_ok=True)
            tmp.unlink(missing_ok=True)


CHUNK_VERSION = 2


def _stamp(path: str) -> tuple[int, int]:
    stat = Path(path).stat()
    return stat.st_size, stat.st_mtime_ns


def _identity(src: SourceTrack) -> tuple[object, ...]:
    return src.sha256, _stamp(src.media), src.offset_s, src.duration_s, src.width, src.height


def _chunk_key(t: CompiledTimeline, shot: Shot, proxy: bool, codec: str, encoder: str) -> str:
    c = t.doc.canvas
    start = shot.start_frame
    screen = t.doc.sources[shot.source]
    ops: list[object] = []
    layout = t.doc.over.get("layout")
    layouts = {str(layout)}
    cursor = None
    for op, lo, hi in t.pins:
        if hi <= start or lo >= shot.end_frame or op.name not in ("layout", "cam", "zoom", "place", "text", "hook"):
            continue
        stamps: list[object] = []
        opts = options(op.args)
        if op.name in ("layout", "cam"):
            layouts.add(op.args[1])
        if op.name == "zoom" and zoom_follow(op) == "cursor":
            path = screen.path + ".cursor.json"
            cursor = _stamp(path) if Path(path).exists() else None
        if op.name == "place":
            name = op.args[1]
            stamps.append(_stamp(t.doc.assets[name].path if name in t.doc.assets else name))
        if opts.get("depth") == "behind":
            matte, origin = matte_for(t, opts.get("matte", ""), lo, hi)
            stamps.append((_stamp(matte), origin - start))
        args = tuple(a for a in op.args[1:] if not a.startswith(("to=", "dur=")))
        ops.append((op.name, args, lo - start, hi - start, stamps))
    camera = None
    if any(x in ("split", "camera", "full") or x.startswith("inset") for x in layouts):
        camera = next((_identity(s) for s in t.tracks(shot) if s.role == "camera" and s.width and s.height), None)
    payload = (
        CHUNK_VERSION,
        proxy,
        codec,
        encoder,
        *_size(t, proxy),
        c.fps_num,
        c.fps_den,
        "yuv420p",
        _identity(screen),
        shot.start_s,
        shot.end_s,
        shot.speed,
        shot.end_frame - start,
        camera,
        cursor,
        ops,
        layout,
        t.doc.over.get("captions"),
    )
    return hashlib.sha256(msgspec.json.encode(payload, order="sorted")).hexdigest()


def _mux(t: CompiledTimeline, out: Path, listing: Path, master: Path) -> None:
    tmp = out.with_name(f"{uuid4()}{out.suffix}")
    try:
        media.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-f",
                "concat",
                "-safe",
                "0",
                "-i",
                listing,
                "-i",
                master,
                "-map",
                "0:v",
                "-map",
                "1:a",
                "-c:v",
                "copy",
                "-video_track_timescale",
                str(t.doc.canvas.fps_num),
                "-c:a",
                "aac",
                "-b:a",
                "192k",
                "-movflags",
                "+faststart",
                tmp,
            ],
            timeout=7200,
            nice=True,
        )
        tmp.replace(out)
    finally:
        tmp.unlink(missing_ok=True)


def _chunks(
    t: CompiledTimeline, shots: tuple[Shot, ...], cache: Cache, folder: Path, proxy: bool, codec: str, encoder: str
) -> tuple[Path, int]:
    rendered = 0
    listing = folder / "list.txt"
    c = t.doc.canvas
    # Concat reads durations in microseconds. Round absolute boundaries once to avoid accumulating error.
    tick = Fraction(1_000_000 * c.fps_den, c.fps_num)
    with listing.open("w") as stream:
        for i, shot in enumerate(shots):
            key = _chunk_key(t, shot, proxy, codec, encoder)
            path = cache.chunk(key)
            if not cache.reusable(key, path):
                _span(t, path, shot.start_frame, shot.end_frame, proxy, encoder, chunk=True)
                rendered += 1
            cache.register(key, "chunk", path)
            # Keep this render's files alive even if gc runs during the audio pass.
            link = folder / f"{encoder}-{i}.mp4"
            link.hardlink_to(path)
            us = round(shot.end_frame * tick) - round(shot.start_frame * tick)
            stream.write(f"file {link.name}\nduration {us / 1_000_000:.6f}\n")
    return listing, rendered


def _chunked(
    t: CompiledTimeline, out: Path, root: Path, proxy: bool, codec: str, *, shots: tuple[Shot, ...] | None = None
) -> dict[str, int]:
    if shots is None:
        shots = t.shots
    out.parent.mkdir(parents=True, exist_ok=True)
    cache = Cache(root)
    try:
        with TemporaryDirectory(dir=cache.root) as work:
            folder = Path(work)
            for encoder in _encoders(codec):
                try:
                    listing, rendered = _chunks(t, shots, cache, folder, proxy, codec, encoder)
                    break
                except media.ToolFailed:
                    if not encoder.endswith("_nvenc"):
                        raise
            else:
                raise media.ToolFailed("No video encoder available")
            master = folder / "master.wav"
            _span(t, master, shots[0].start_frame, shots[-1].end_frame, proxy, "")
            _mux(t, out, listing, master)
            return dict(total=len(shots), rendered=rendered, reused=len(shots) - rendered)
    finally:
        cache.db.close()
