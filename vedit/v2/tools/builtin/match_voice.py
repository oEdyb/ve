import math
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from msgspec.structs import replace

from vedit import media
from vedit.v2.core.schema import Op, Refused
from vedit.v2.inspect import audio_slice
from vedit.v2.tools.registry import ParamSpec, Result, ToolCtx, ToolSpec


def measure(path: Path) -> dict[str, float]:
    samples = media.decode_mono(path, 16000)
    frames = np.pad(samples, (0, (-len(samples)) % 320)).reshape(-1, 320)
    levels = np.sqrt(np.mean(frames**2, axis=1))
    active = levels[levels >= max(float(np.max(levels)) * 0.1, 0.0001)]
    if not active.size:
        raise Refused("No audible speech", "ve listen at 0s")
    return dict(
        rms_db=20 * math.log10(math.sqrt(float(np.sum(active**2)) / active.size)),
        floor_db=20 * math.log10(max(1e-8, float(np.sort(levels)[len(levels) // 10]))),
        lufs=media.loudness(path)[0],
    )


def run(ctx: ToolCtx, params: dict[str, str]) -> Result:
    t = ctx.compiled
    ref = params.get("ref", "0")
    if ref.isdigit() and int(ref) < len(t.shots):
        ref = t.shots[int(ref)].id
    if not any(s.id == ref for s in t.shots):
        raise Refused("Unknown reference", "ve show cuts")
    t = replace(t, pins=tuple(p for p in t.pins if p[0].name not in ("audio-fx", "music", "sfx")))
    with TemporaryDirectory() as folder:
        levels = {
            s.id: measure(audio_slice(replace(t, shots=(s,)), s.start_frame / t.fps, s.end_frame / t.fps, Path(folder))) for s in t.shots
        }
    ops: list[Op] = []
    for key, m in levels.items():
        gain = round(min(12, max(-12, levels[ref]["rms_db"] - m["rms_db"])), 2)
        m["gain_db"] = gain
        ops.append(Op("audio-fx", (key, f"gain={gain}")))
    return Result(
        dict(clips=dict(list(levels.items())[:100]), total=len(levels), truncated=len(levels) > 100, reference=ref, eq="flat"), tuple(ops)
    )


TOOL = ToolSpec(
    "match-voice", "Match active speech levels within ±12 dB", {"ref": ParamSpec("cut id or index")}, run, effects=("timeline",)
)
