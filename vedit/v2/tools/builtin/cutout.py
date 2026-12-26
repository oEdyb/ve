from pathlib import Path

from msgspec.structs import replace

from vedit import gpu, media
from vedit.v2.core.schema import AssetItem, BackendUnavailable, Refused
from vedit.v2.core.timeline import span_fingerprint
from vedit.v2.inspect import frame
from vedit.v2.render import render
from vedit.v2.tools.registry import ParamSpec, Result, ToolCtx, ToolSpec


def run(ctx: ToolCtx, params: dict[str, str]) -> Result:
    if not (media.MATTE_TOOL / "pyproject.toml").exists() or not Path("/dev/nvidia0").exists():
        raise BackendUnavailable("Matte requires CUDA and vematte", "ve tools")
    t = ctx.compiled
    left, _, right = params["target"].partition("-")
    a = frame(t, left)
    b = frame(t, right) if right else min(t.frames, a + round(t.fps))
    if not 0 <= a < b <= t.frames:
        raise Refused("Invalid target", "ve run cutout target=0s-1s")
    key = f"alpha-{t.doc.rev}-{a}-{b}"
    if ctx.dry:
        return Result(dict(asset=key), assets={key: AssetItem("", "alpha", "", span=f"{a}-{b}")})
    folder = (ctx.root / ".ve/assets") / key
    # The suggested repair must work even when a layer already needs this matte.
    base = replace(t, pins=tuple(p for p in t.pins if p[0].name not in ("text", "hook", "place", "transition")))
    clip = render(base, folder / "input.mp4", start=a, end=b, backend="ffmpeg")
    c = t.doc.canvas
    media.matte_blocks(clip, c.width, c.height, t.fps, 0, [(0, 0, 0, b - a)], [], folder, gpu.Need("vematte", 1800, 0))
    out = folder / "00000.mkv"
    return Result(
        dict(asset=key),
        assets={key: AssetItem(str(out), "alpha", media.sha256(out), span=f"{a}-{b}", fingerprint=span_fingerprint(t, a, b))},
    )


TOOL = ToolSpec("cutout", "Generate alpha for a program span", dict(target=ParamSpec("pin or A-B", True)), run, effects=("assets",))
