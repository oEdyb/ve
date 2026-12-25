import base64
import hashlib
import json
import math
import struct
import zlib
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor  # noqa: TID251 - zlib only, no GPU work
from pathlib import Path
from tempfile import TemporaryDirectory

from vedit import media
from vedit.v2.tools._cdp import Interrupted, chrome

CSP = "default-src 'none'; script-src 'unsafe-inline' file:; style-src 'unsafe-inline' file:; img-src file: data: blob:; font-src file: data:; connect-src 'none'; form-action 'none'; frame-src 'none'"
SEEK = """(async (i,fps,dur)=>{
 const t=i/fps;
 if(document.fonts?.ready)await document.fonts.ready;
 await Promise.all(Array.from(document.images,im=>im.decode().catch(()=>{})));
 const seek=a=>{a.pause();a.currentTime=t*1000};
 document.getAnimations().forEach(seek);
 // SVG animations run on each SVG's own clock, which getAnimations() leaves out. Set every clock the page leaves running.
 // One the page paused, or set after this did, keeps the page's time from then on. null marks those.
 if(!window.__veSvgClocks)Object.defineProperty(window,'__veSvgClocks',{value:new WeakMap()});
 const clocks=window.__veSvgClocks;
 const svgs=()=>Array.from(document.querySelectorAll('svg')).filter(s=>
   ['pauseAnimations','setCurrentTime','getCurrentTime','animationsPaused'].every(m=>typeof s[m]==='function'));
 const ours=s=>{const at=clocks.get(s);
   return at===undefined?!s.animationsPaused():at!==null&&s.animationsPaused()&&Math.abs(s.getCurrentTime()-at)<1e-4};
 const clock=s=>{if(ours(s)){s.pauseAnimations();s.setCurrentTime(t);clocks.set(s,t)}else clocks.set(s,null)};
 svgs().forEach(clock);
 // Wait for an async hook, whichever frame made its promise. A returned GSAP timeline or anime.js animation is also
 // thenable, but settles only when it ends.
 const settle=value=>Object.prototype.toString.call(value)==='[object Promise]'?value:undefined;
 await settle(window.__veFrame?.(i,fps,dur));
 await settle(window.__veSeek?.(t));
 // Those functions can start animations. One they paused keeps the time they gave it.
 document.getAnimations().filter(a=>a.playState==='running').forEach(seek);
 svgs().forEach(clock);
 await new Promise(resolve=>requestAnimationFrame(()=>requestAnimationFrame(resolve)));
})"""


SIGNALS = """window.__veSignal = t => {
  const c = window.__veContext;
  const index = Math.floor((t + (c.offset_s || 0)) / c.bucket_s + 1e-9);
  const at = levels => levels?.[Math.min(index, levels.length - 1)] ?? 0;
  return {audio:at(c.audio), motion:at(c.motion),
          word:c.words?.find(w => w.start_s <= t && t < w.end_s) ?? null};
};"""
# The probe gives both names the shape the real run gives them. Any use of the context, short of passing it on,
# reaches a trap and reports, and the signal function reads the context. Passing it into a structured clone throws.
PROBE = f"""(() => {{
  const report = window.__veRead;
  delete window.__veRead;
  const traps = new Proxy({{}}, {{get: (_, trap) => (...args) => (report(trap), Reflect[trap](...args))}});
  window.__veContext = new Proxy({{}}, traps);
  {SIGNALS}
}})();"""


def deflate(data: bytes) -> bytes:
    """Chrome's fast PNG with its pixel stream compressed again. Every other chunk and every pixel byte stays the same."""
    head: list[bytes] = []
    idat: list[bytes] = []
    tail: list[bytes] = []
    at = 8
    try:
        while at < len(data):
            (n,) = struct.unpack_from(">I", data, at)
            if data[at + 4 : at + 8] == b"IDAT":
                idat.append(data[at + 8 : at + 8 + n])
            else:
                (tail if idat else head).append(data[at : at + 12 + n])
            at += 12 + n
        packed = zlib.compress(zlib.decompress(b"".join(idat)), 4)
    except (struct.error, zlib.error):
        return data
    out = b"".join(
        [data[:8], *head, struct.pack(">I", len(packed)), b"IDAT", packed, struct.pack(">I", zlib.crc32(b"IDAT" + packed)), *tail]
    )
    return out if len(out) < len(data) else data


def _shrink(file: Path) -> None:
    data = file.read_bytes()
    if (smaller := deflate(data)) is not data:
        file.with_suffix(".tmp").write_bytes(smaller)
        file.with_suffix(".tmp").replace(file)


def animate(path: Path, out: Path, w: int, h: int, dur: float, fps: float, context: Callable[[], dict[str, object]]) -> dict[str, object]:
    """Capture the page. Call context, which is slow, only for a page that reads __veContext or __veSignal."""
    html = path.read_bytes()
    # Naming them is a shortcut past the discarded first attempt, never proof. The probe decides for every other page.
    if b"__veContext" in html or b"__veSignal" in html:
        return _capture(path, html, out, w, h, dur, fps, context())
    try:
        return _capture(path, html, out, w, h, dur, fps, None)
    except Interrupted:
        return _capture(path, html, out, w, h, dur, fps, context())


def _capture(
    path: Path, html: bytes, out: Path, w: int, h: int, dur: float, fps: float, context: dict[str, object] | None
) -> dict[str, object]:
    """Capture every frame. Without context, raise Interrupted when the page reads it or throws."""
    # The frames go once the plate is made. A discarded probe takes its frames with it.
    with TemporaryDirectory(dir=out.parent) as folder:
        return _frames(Path(folder), path, html, out, w, h, dur, fps, context)


def _frames(
    folder: Path, path: Path, html: bytes, out: Path, w: int, h: int, dur: float, fps: float, context: dict[str, object] | None
) -> dict[str, object]:
    page = folder / "animated.html"
    page.write_bytes(
        f'<!doctype html><meta charset="utf-8"><meta http-equiv="Content-Security-Policy" content="{CSP}"><base href="{path.as_uri()}">'.encode()
        + html
    )
    total = max(1, math.ceil(dur * fps - 1e-9))
    names: set[str] = set()
    formats: set[bytes] = set()
    shrunk: list[Future[None]] = []
    # Two threads compress beside the capture and keep up with it. Waiting files stay on disk, not in memory.
    with ThreadPoolExecutor(2) as pool, chrome(folder, w, h) as client:
        if context is None:
            client.call("Runtime.addBinding", name="__veRead")
            # Any exception, even a caught one, ends the probe. That covers a context passed into a structured clone.
            client.call("Debugger.enable")
            client.call("Debugger.setPauseOnExceptions", state="all")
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
                shrunk.append(pool.submit(_shrink, folder / name))
            # One entry per output frame. Holding a still inside a filter loses frames when Chrome switches between RGB and RGBA.
            (folder / f"{i:06d}.png").symlink_to(name)
        # The page answers in order, so this also delivers a read made just before the last screenshot.
        client.call("Runtime.evaluate", expression="0")
    for job in shrunk:
        job.result()
    # Readers rebuild their filters when the pixel format changes, so copy Chrome's PNGs only when they all match.
    codec = ["-c", "copy"] if len(formats) == 1 else ["-c:v", "png", "-pix_fmt", "rgba"]
    # Run inside the folder: the image2 pattern would read a % in its path.
    media.run(
        ["ffmpeg", "-v", "error", "-f", "image2", "-framerate", str(fps), "-i", "%06d.png", *codec, out.resolve()],
        timeout=300,
        cwd=folder,
    )
    return dict(unique_frames=len(names), total_frames=total)
