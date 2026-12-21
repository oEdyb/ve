import base64
import hashlib
import json
import math
from pathlib import Path

from vedit import media
from vedit.v2.tools._cdp import chrome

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


def animate(path: Path, out: Path, w: int, h: int, dur: float, fps: float, context: dict[str, object] | None = None) -> dict[str, object]:
    folder = out.parent
    page = folder / "animated.html"
    page.write_bytes(
        f'<!doctype html><meta charset="utf-8"><meta http-equiv="Content-Security-Policy" content="{CSP}"><base href="{path.as_uri()}">'.encode()
        + path.read_bytes()
    )
    total = max(1, math.ceil(dur * fps - 1e-9))
    runs: list[tuple[str, int]] = []
    with chrome(folder, w, h) as client:
        bootstrap = (
            "window.__veContext="
            + json.dumps(context or dict(fps=fps, dur=dur))
            + """;
        window.__veSignal = t => {
          const c = window.__veContext;
          const index = Math.floor((t + (c.offset_s || 0)) / c.bucket_s + 1e-9);
          const i = Math.min(index, (c.audio?.length ?? 0) - 1);
          return {audio:c.audio?.[i] ?? 0, motion:c.motion?.[i] ?? 0,
                  word:c.words?.find(w => w.start_s <= t && t < w.end_s) ?? null};
        };"""
        )
        client.call("Page.addScriptToEvaluateOnNewDocument", source=bootstrap)
        client.call("Page.navigate", url=page.as_uri())
        client.wait_event("Page.loadEventFired", timeout=15.0)
        for i in range(total):
            client.call("Runtime.evaluate", expression=f"{SEEK}({i},{fps},{dur})", awaitPromise=True)
            data = base64.b64decode(client.call("Page.captureScreenshot", format="png", fromSurface=True)["data"])
            name = hashlib.sha256(data).hexdigest() + ".png"
            if runs and runs[-1][0] == name:
                runs[-1] = (name, runs[-1][1] + 1)
            else:
                runs.append((name, 1))
                if not (folder / name).exists():
                    (folder / name).write_bytes(data)
    # Give each still the output time base. Repeat the last file to anchor its end.
    manifest = folder / "frames.ffconcat"
    manifest.write_text(
        "ffconcat version 1.0\n"
        + "".join(f"file '{name}'\noption framerate {fps}\nduration {n / fps:.9f}\n" for name, n in runs)
        + f"file '{runs[-1][0]}'\noption framerate {fps}\n"
    )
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
            manifest,
            "-vf",
            f"fps={fps}",
            "-frames:v",
            str(total),
            "-fps_mode",
            "cfr",
            "-r",
            str(fps),
            "-c:v",
            "png",
            "-pix_fmt",
            "rgba",
            out,
        ],
        timeout=300,
    )
    return dict(unique_frames=len({name for name, _ in runs}), total_frames=total)
