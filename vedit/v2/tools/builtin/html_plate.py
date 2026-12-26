import math
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image

from vedit import media
from vedit.v2.core.schema import AssetItem, Op, Refused
from vedit.v2.core.timeline import CompiledTimeline, resolve
from vedit.v2.ingest import read_words
from vedit.v2.signals import analyze_timeline
from vedit.v2.tools._animation import animate
from vedit.v2.tools.registry import ParamSpec, Result, ToolCtx, ToolSpec


def _start(t: CompiledTimeline, target: str) -> int:
    lo = next((s.start_frame for s in t.shots if s.id == target), None)
    return resolve(t, target, read_words(t.doc)) if lo is None else lo


def _context(ctx: ToolCtx, lo: int, dur: float, fps: float) -> dict[str, object]:
    t = ctx.compiled
    transcript = read_words(t.doc)
    hi = min(t.frames, lo + round(dur * t.fps))
    start, end = lo / t.fps, hi / t.fps
    signals = analyze_timeline(t, ctx.root)
    step = signals["bucket_s"]
    first = max(0, min(len(signals["audio"]) - 1, math.floor(start / step)))
    last = math.ceil(end / step)
    words: list[dict[str, object]] = []
    cuts: list[float] = []
    for shot in t.shots:
        if shot.start_frame >= hi or shot.end_frame <= lo:
            continue
        at = shot.start_frame / t.fps - start
        if at > 0:
            cuts.append(at)
        for word in transcript.get(shot.source, []):
            a = max(0.0, at + (max(shot.start_s, word.start_s) - shot.start_s) / shot.speed)
            b = min(end - start, at + (min(shot.end_s, word.end_s) - shot.start_s) / shot.speed)
            if a < b:
                words.append(dict(text=word.text, start_s=a, end_s=b))
    return dict(
        fps=fps,
        dur=dur,
        start_s=start,
        end_s=end,
        bucket_s=step,
        offset_s=start - first * step,
        audio=signals["audio"][first:last],
        motion=signals["motion"][first:last],
        words=words,
        cuts=cuts,
    )


def run(ctx: ToolCtx, params: dict[str, str]) -> Result:
    path = (ctx.root / params["file"]).resolve()
    if not path.is_file() or path.suffix.lower() not in (".html", ".htm"):
        raise Refused("Expected HTML file", "ve run html file=plate.html target=0s")
    c = ctx.doc.canvas
    try:
        dur = float(params["dur"].removesuffix("s")) if "dur" in params else None
        fps = float(params.get("fps", str(c.fps)))
        if (
            (dur is not None and not 0 < dur <= 30)
            or not math.isfinite(fps)
            or not 1 <= fps <= 60
            or params.get("depth", "front") not in ("front", "behind")
        ):
            raise ValueError
    except ValueError as e:
        raise Refused("Invalid plate duration, fps (1..60) or depth", "ve run html file=plate.html target=0s dur=2s") from e
    if ctx.dry:
        dry_args = [params["target"], "html-dry"]
        if dur:
            dry_args.append(f"dur={dur:g}s")
        if params.get("depth") == "behind":
            dry_args.append("depth=behind")
        return Result(dict(file=str(path)), (Op("place", tuple(dry_args)),))
    data: dict[str, object] = {}
    folder = ctx.root / ".ve/assets"
    folder.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=folder) as temp:
        plate = Path(temp) / ("plate.mkv" if dur else "plate.png")
        try:
            if dur:
                lo = _start(ctx.compiled, params["target"])
                data = animate(path, plate, c.width, c.height, dur, fps, partial(_context, ctx, lo, dur, fps))
            else:
                static = Path(temp) / "static.html"
                static.write_bytes(
                    (
                        f"""<!doctype html><meta charset="utf-8"><meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline' file:; img-src file: data:; font-src file: data:"><base href="{path.as_uri()}">"""
                    ).encode()
                    + path.read_bytes()
                )
                media.run(
                    [
                        "google-chrome-stable",
                        "--headless",
                        "--disable-gpu",
                        "--hide-scrollbars",
                        "--disable-background-networking",
                        "--disable-extensions",
                        f"--user-data-dir={temp}/profile",
                        f"--window-size={c.width},{c.height}",
                        "--default-background-color=00000000",
                        f"--screenshot={plate}",
                        static.as_uri(),
                    ],
                    timeout=30,
                )
                with Image.open(plate) as im:
                    im.verify()
        except Exception as e:
            raise Refused(
                f"Chrome rasterization failed. Check google-chrome-stable or supply a PNG. {e}", 've do "place 0s plate.png"'
            ) from e
        sha = media.sha256(plate)
        key = "html-" + sha[:16]
        out = folder / f"{key}{plate.suffix}"
        plate.replace(out)
    args = [params["target"], key]
    if dur:
        args.append(f"dur={dur:g}s")
    if params.get("depth") == "behind":
        args.append("depth=behind")
    return Result(dict(asset=key, **data), (Op("place", tuple(args)),), {key: AssetItem(str(out), "plate_video" if dur else "png", sha)})


TOOL = ToolSpec(
    "html",
    "Rasterize static or animated HTML (hooks: window.__veFrame(i,fps,dur) / window.__veSeek(t))",
    dict(
        file=ParamSpec("HTML path", True),
        target=ParamSpec("pin", True),
        dur=ParamSpec("animation duration up to 30s"),
        fps=ParamSpec("frames per second (1..60)"),
        depth=ParamSpec("front or behind"),
    ),
    run,
    effects=("assets", "timeline"),
)
