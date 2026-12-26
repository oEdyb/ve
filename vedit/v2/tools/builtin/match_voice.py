import math
from itertools import groupby
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from msgspec.structs import replace

from vedit import media
from vedit.v2.core.ops import effect_slot
from vedit.v2.core.schema import Op, Refused
from vedit.v2.core.timeline import Shot, audio_sources, source_mix
from vedit.v2.inspect import audio_slice
from vedit.v2.tools.registry import ParamSpec, Result, ToolCtx, ToolSpec


def measure(path: Path) -> dict[str, float] | None:
    samples = media.decode_mono(path, 16000)
    frames = np.pad(samples, (0, (-len(samples)) % 320)).reshape(-1, 320)
    levels = np.sqrt(np.mean(frames**2, axis=1))
    active = levels[levels >= max(float(np.max(levels)) * 0.1, 0.0001)]
    if not active.size:
        return None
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
    track = params.get("track", "microphone")
    if track not in ("microphone", "all"):
        raise Refused("Expected track=microphone or track=all", "ve run match-voice --help")
    has_system = any(src.role == "system" for shot in t.shots for src in audio_sources(t, shot))
    t = source_mix(t, track)
    # Keep the legacy no-op for a lone, unedited source. Otherwise automated
    # leveling has its own layer so it cannot overwrite a manual adjustment.
    layered = has_system or len(t.shots) > 1 or any(op.name == "audio-fx" for op, _, _ in t.pins)
    bus = track if has_system else "all"
    target: tuple[str, ...] = ("track=microphone",) if bus == "microphone" else ()
    if layered:
        target += ("layer=match",)
    slots = {effect_slot(Op("audio-fx", (shot.id, "gain=0", *target))) for shot in t.shots}
    t = replace(t, pins=tuple(pin for pin in t.pins if effect_slot(pin[0]) not in slots))
    levels: dict[str, dict[str, float]] = {}
    skipped: list[str] = []

    def measure_shot(shot: Shot) -> dict[str, float] | None:
        with TemporaryDirectory() as folder:
            clip = audio_slice(replace(t, shots=(shot,)), shot.start_frame / t.fps, shot.end_frame / t.fps, Path(folder))
            return measure(clip)

    # Each worker holds decoded PCM and analysis arrays. Keep long takes serial
    # and consume each run in timeline order so the first audible cut stays the reference.
    for short, group in groupby(t.shots, key=lambda s: s.end_frame - s.start_frame <= 60 * t.fps):
        shots = list(group)
        results = media.parallel(measure_shot, shots) if short and len(shots) > 1 else map(measure_shot, shots)
        for shot, level in zip(shots, results, strict=True):
            if level is not None:
                levels[shot.id] = level
            else:
                skipped.append(shot.id)
    if "ref" not in params and levels:
        ref = next(iter(levels))
    if ref not in levels:
        fix = f"ve run match-voice ref={next(iter(levels))}" if levels else "ve listen at 0s"
        raise Refused(f"No audible speech in reference {ref}", fix)
    ops: list[Op] = []
    for key, m in levels.items():
        gain = round(min(12, max(-12, levels[ref]["rms_db"] - m["rms_db"])), 2)
        m["gain_db"] = gain
        ops.append(Op("audio-fx", (key, f"gain={gain}", *target)))
    return Result(
        dict(
            track=track,
            skipped=skipped[:100],
            skipped_total=len(skipped),
            clips=dict(list(levels.items())[:100]),
            total=len(levels),
            truncated=len(levels) > 100,
            reference=ref,
            eq="flat",
        ),
        tuple(ops),
    )


TOOL = ToolSpec(
    "match-voice",
    "Match speech levels within ±12 dB, leaving system sound unchanged by default",
    {
        "ref": ParamSpec("reference cut ID or index (default first audible)"),
        "track": ParamSpec("microphone (default) or all for combined source audio"),
    },
    run,
    effects=("timeline",),
)
