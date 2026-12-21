from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from uuid import uuid4

from vedit import media
from vedit.v2.core.schema import BackendUnavailable, HardCheck

from . import klippt
from .core.ops import focus, gain_db, options, zoom_follow
from .core.scene import FALLBACK, compile_scene, klippt_unsupported
from .core.schema import Refused, SourceTrack
from .core.timeline import CompiledTimeline, audio_sources, audio_window
from .layers import picture, segments, soundtrack
from .tools.builtin.cursor_zoom import samples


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
    start: float = 0,
    end: float | None = None,
    video_filter: str = "",
) -> Path:
    if backend == "klippt" and (reasons := klippt_unsupported(t)):
        raise BackendUnavailable(", ".join(reasons), FALLBACK)
    if any(f.sev == "hard" for f in t.findings):
        raise HardCheck("Timeline has hard findings", "ve show findings")
    if any(Path(p).resolve() == out.resolve() for s in t.doc.sources.values() for p in (s.path, s.media)):
        raise Refused("Would overwrite source", "ve render --out new.mp4")
    stop = min(t.frames, end if end is not None else t.frames)
    if start < 0 or stop <= start:
        raise Refused("Empty inspection range", "ve show cuts")
    audio_only = out.suffix == ".wav"
    still = out.suffix == ".png"
    if backend == "klippt" or (backend == "auto" and klippt.available()):
        try:
            if video_filter or int(start) != start or int(stop) != stop:
                raise BackendUnavailable("FFmpeg filter or subframe range", FALLBACK)
            scene = compile_scene(t, proxy)
            kind = "still" if still else "audio" if audio_only else "video"
            interval = (int(start), int(start) + 1 if still else int(stop)) if still or start or stop != t.frames else None
            out.parent.mkdir(parents=True, exist_ok=True)
            for op, lo, hi in t.pins:
                if op.name == "zoom" and zoom_follow(op) == "cursor":
                    for shot in t.shots:
                        if shot.start_frame < hi and shot.end_frame > lo:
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
    c = t.doc.canvas
    w, h = (c.width // 2, c.height // 2) if proxy else (c.width, c.height)
    rate = f"{c.fps_num}/{c.fps_den}"
    args: list[str | Path] = ["ffmpeg", "-v", "error", "-filter_complex_threads", "2"]
    filters: list[str] = []
    parts: list[str] = []
    count = 0

    def add(src: SourceTrack, at: float, duration: float) -> int:
        nonlocal count
        args.extend(["-ss", str(max(0, at)), "-t", str(duration + 0.2), "-i", src.media])
        count += 1
        return count - 1

    for i, (shot, a, b, active) in enumerate(segments(t, start, stop)):
        n = round(b - a)
        duration = (b - a) * shot.speed / t.fps
        at = shot.source_at(a, t.fps)
        sources = t.tracks(shot)
        screen = sources[0]
        if not audio_only:
            cam = next((s for s in sources if s.role == "camera"), None)
            layout = next((op.args[1] for op in reversed(active) if op.name in ("layout", "cam")), t.doc.over.get("layout"))
            split = cam is not None and layout == "split"
            main = cam if cam and layout in ("camera", "full") else screen
            zoom = next((op for op in reversed(active) if op.name == "zoom"), None)
            crop = ""
            if zoom and (z := float(zoom.args[1])) > 1:
                fx, fy = _cursor_focus(screen, at - screen.offset_s, duration) if zoom_follow(zoom) == "cursor" else focus(zoom)
                crop = f"crop=trunc(iw/{z}/2)*2:trunc(ih/{z}/2)*2:'max(0,min(iw-ow,trunc(iw*{fx}-ow/2)))':'max(0,min(ih-oh,trunc(ih*{fy}-oh/2)))',"
            for j, src in enumerate([screen, cam] if split and cam else [main]):
                height = h // 2 if split else h
                pos = at - src.offset_s
                label = f"p{i}_{j}" if split else f"v{i}"
                if src.width and pos < src.duration_s and pos + duration > 0:
                    idx = add(src, pos, duration)
                    fit = (
                        f"scale={w}:{height}:force_original_aspect_ratio=increase:force_divisible_by=2,crop={w}:{height}"
                        if split
                        else f"scale={w}:{height}:force_original_aspect_ratio=decrease:force_divisible_by=2,pad={w}:{height}:(ow-iw)/2:(oh-ih)/2"
                    )
                    seg_crop = crop if src is screen else ""
                    vf = f"[{idx}:v]setpts=(PTS-STARTPTS)/{shot.speed},fps={rate},{seg_crop}{fit},setsar=1,format=yuv420p,tpad=start={max(0, round(-pos * t.fps / shot.speed))}:stop_mode=clone:stop={n}"
                else:
                    vf = f"color=black:s={w}x{height}:r={rate}"
                filters.append(f"{vf},trim=end_frame={n},setpts=PTS-STARTPTS[{label}]")
            if split:
                filters.append(f"[p{i}_0][p{i}_1]vstack[v{i}]")
            parts.append(f"[v{i}]")
    v, audio = not audio_only, not still
    if v:
        filters.append("".join(parts) + f"concat=n={len(parts)}:v=1:a=0[video]")
    if audio:
        samples = round(stop * 48000 / t.fps) - round(start * 48000 / t.fps)
        filters.append(f"anullsrc=r=48000:cl=stereo,atrim=end_sample={samples}[silence]")
        labels = ["[silence]"]
        for shot in t.shots:
            left = max(start / t.fps, shot.audio_start_s)
            right = min(stop / t.fps, shot.audio_end_s)
            for src in audio_sources(t, shot):
                begin, finish, seek = audio_window(shot, src, t.fps, left, right)
                if finish <= begin:
                    continue
                length = (finish - begin) * shot.speed
                idx = add(src, seek, length)
                delay = round(begin * 48000) - round(start * 48000 / t.fps)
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
                for op, lo, hi in t.pins:
                    if op.name != "audio-fx":
                        continue
                    gain = gain_db(op)
                    if op.args[0] == shot.id and not options(op.args):
                        chain.append(f"volume={gain}dB")
                    elif not any(s.id == op.args[0] and s.id != shot.id for s in t.shots):
                        chain.append(f"volume={gain}dB:enable='gte(t,{lo / t.fps - begin})*lt(t,{hi / t.fps - begin})'")
                dur_out = finish - begin
                fade = min(0.01, dur_out / 4)
                if fade > 0.0005:
                    chain.extend([f"afade=t=in:st=0:d={fade:.4f}", f"afade=t=out:st={max(0.0, dur_out - fade):.4f}:d={fade:.4f}"])
                chain.extend([f"atrim=end_sample={round(finish * 48000) - round(begin * 48000)}", f"adelay={delay}S:all=1"])
                label = f"[m{idx}]"
                filters.append(
                    f"[{idx}:a]aresample=48000,aformat=channel_layouts=stereo,asetpts=PTS-STARTPTS,atrim=duration={length},"
                    + ",".join(chain)
                    + label
                )
                labels.append(label)
        filters.append("".join(labels) + f"amix=inputs={len(labels)}:duration=first:normalize=0[audio]")
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(f"{uuid4()}{out.suffix}")
    graph = tmp.with_suffix(".filters")
    with TemporaryDirectory() as folder:
        try:
            if v:
                label, count = picture(t, start, stop, args, filters, count, Path(folder), w, h)
                filters.append(f"{label}setpts=N/({rate}*TB)" + ("," + video_filter if video_filter else "") + "[out]")
            mix = soundtrack(t, start, stop, args, filters, count) if audio else ""
            args += ["-/filter_complex", graph]
            if v:
                args += ["-map", "[out]"]
            if audio:
                filters.append(f"{mix}alimiter=limit=0.95:level=0:latency=1[master]")
                args += ["-map", "[master]"]
                if audio_only:
                    args += ["-ar", "48000", "-ac", "2", "-c:a", "pcm_s16le"]
            graph.write_text(";\n".join(filters))
            if still:
                args += ["-frames:v", "1"]
            elif not audio_only:
                cpu = {"h264": "libx264", "hevc": "libx265", "av1": "libsvtav1"}[codec]
                args += ["-r", rate, "-pix_fmt", "yuv420p", "-c:a", "aac", "-movflags", "+faststart"]
                if Path("/dev/nvidia0").exists():
                    try:
                        media.run([*args, "-c:v", codec + "_nvenc", "-preset", "p2", "-cq", "23" if proxy else "17", tmp], timeout=7200)
                        tmp.replace(out)
                        return out
                    except media.ToolFailed:
                        tmp.unlink(missing_ok=True)
                args += ["-c:v", cpu, "-preset", "10" if codec == "av1" else "veryfast", "-crf", "23" if proxy else "17"]
            media.run([*args, tmp], timeout=7200)
            tmp.replace(out)
        finally:
            graph.unlink(missing_ok=True)
            tmp.unlink(missing_ok=True)
    return out
