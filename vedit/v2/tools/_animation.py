import base64
import hashlib
import json
import math
from collections.abc import Callable
from pathlib import Path
from tempfile import mkdtemp

from vedit import media
from vedit.v2.tools._cdp import BindingCalled, chrome

CSP = "default-src 'none'; script-src 'unsafe-inline' file:; style-src 'unsafe-inline' file:; img-src file: data: blob:; font-src file: data:; connect-src 'none'; form-action 'none'; frame-src 'none'"
SEEK = """(async (i,fps,dur)=>{
 const t=i/fps;
 if(document.fonts?.ready)await document.fonts.ready;
 await Promise.all(Array.from(document.images,im=>im.decode().catch(()=>{})));
 document.getAnimations().forEach(a=>{a.pause();a.currentTime=t*1000});
 await window.__veFrame?.(i,fps,dur);
 await window.__veSeek?.(t);
 await new Promise(resolve=>requestAnimationFrame(()=>requestAnimationFrame(resolve)));
})"""


SIGNALS = """window.__veSignal = t => {
  const c = window.__veContext;
  const index = Math.floor((t + (c.offset_s || 0)) / c.bucket_s + 1e-9);
  const i = Math.min(index, (c.audio?.length ?? 0) - 1);
  return {audio:c.audio?.[i] ?? 0, motion:c.motion?.[i] ?? 0,
          word:c.words?.find(w => w.start_s <= t && t < w.end_s) ?? null};
};"""
# Any read, however the page spells it, runs the getter. Writes act like writes to a plain property.
PROBE = """(() => {
  const report = window.__veRead;
  delete window.__veRead;
  for (const name of ['__veContext', '__veSignal']) Object.defineProperty(window, name, {
    configurable: true, enumerable: true, get() { report(name); },
    set(value) { Object.defineProperty(window, name, {value, writable: true, configurable: true, enumerable: true}); },
  });
})();"""


def animate(path: Path, out: Path, w: int, h: int, dur: float, fps: float, context: Callable[[], dict[str, object]]) -> dict[str, object]:
    """Capture the page. Call context, which is slow, only for a page that reads __veContext or __veSignal."""
    html = path.read_bytes()
    # Naming them is a shortcut past the discarded first attempt, never proof. The probe decides for every other page.
    if b"__veContext" in html or b"__veSignal" in html:
        return _capture(path, html, out, w, h, dur, fps, context())
    try:
        return _capture(path, html, out, w, h, dur, fps, None)
    except BindingCalled:
        return _capture(path, html, out, w, h, dur, fps, context())


def _capture(
    path: Path, html: bytes, out: Path, w: int, h: int, dur: float, fps: float, context: dict[str, object] | None
) -> dict[str, object]:
    """Capture every frame. Without context, raise BindingCalled when the page reads it."""
    folder = Path(mkdtemp(dir=out.parent))
    page = folder / "animated.html"
    page.write_bytes(
        f'<!doctype html><meta charset="utf-8"><meta http-equiv="Content-Security-Policy" content="{CSP}"><base href="{path.as_uri()}">'.encode()
        + html
    )
    total = max(1, math.ceil(dur * fps - 1e-9))
    names: set[str] = set()
    formats: set[bytes] = set()
    with chrome(folder, w, h) as client:
        if context is None:
            client.call("Runtime.addBinding", name="__veRead")
        bootstrap = PROBE if context is None else f"window.__veContext={json.dumps(context)};{SIGNALS}"
        client.call("Page.addScriptToEvaluateOnNewDocument", source=bootstrap)
        client.call("Page.navigate", url=page.as_uri())
        client.wait_event("Page.loadEventFired", timeout=15.0)
        for i in range(total):
            client.call("Runtime.evaluate", expression=f"{SEEK}({i},{fps},{dur})", awaitPromise=True)
            data = base64.b64decode(client.call("Page.captureScreenshot", format="png", fromSurface=True, optimizeForSpeed=True)["data"])
            name = hashlib.sha256(data).hexdigest() + ".png"
            if name not in names:
                names.add(name)
                formats.add(data[24:29])  # IHDR bit depth to interlace
                (folder / name).write_bytes(data)
            # One entry per output frame. Holding a still inside a filter loses frames when Chrome switches between RGB and RGBA.
            (folder / f"{i:06d}.png").symlink_to(name)
        # The page answers in order, so this also delivers a read made just before the last screenshot.
        client.call("Runtime.evaluate", expression="0")
    # Readers rebuild their filters when the pixel format changes, so copy Chrome's PNGs only when they all match.
    codec = ["-c", "copy"] if len(formats) == 1 else ["-c:v", "png", "-pix_fmt", "rgba"]
    # Run inside the folder: the image2 pattern would read a % in its path.
    media.run(
        ["ffmpeg", "-v", "error", "-f", "image2", "-framerate", str(fps), "-i", "%06d.png", *codec, out.resolve()],
        timeout=300,
        cwd=folder,
    )
    return dict(unique_frames=len(names), total_frames=total)
