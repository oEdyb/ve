"""Translate frozen timeline data to openscreen-compositor Scene v1."""

from collections.abc import Callable, Iterable, Iterator, Sequence
from math import ceil
from unicodedata import category

from .audio import audio_plan
from .ops import focus, gain_db, options, text_content, zoom_ease, zoom_follow
from .schema import BackendUnavailable, Op
from .timeline import CompiledTimeline, audio_sources, audio_window

KLIPPT_LAYOUTS = {"split": "vertical-stack", "screen": "no-webcam"}
FALLBACK = "use --backend auto or --backend ffmpeg"


def _layout(t: CompiledTimeline) -> str:
    return next((op.args[1] for op, _, _ in reversed(t.pins) if op.name == "layout"), str(t.doc.over.get("layout", "screen")))


def klippt_unsupported(compiled: CompiledTimeline) -> list[str]:
    t = compiled
    reasons: list[str] = []
    if t.doc.canvas.fps_den != 1:
        reasons.append("fractional fps")
    if t.doc.tracks.overlays or any(op.name == "place" for op, _, _ in t.pins):
        reasons.append("place overlays are unavailable on Linux")
    if any(op.name == "place" and "fade" in options(op.args) for op, _, _ in t.pins):
        reasons.append("place fade= requires FFmpeg")
    for name in ("mute", "duck", "transition"):
        if any(op.name == name for op, _, _ in t.pins):
            reasons.append(f"{name} requires FFmpeg")
    for flag in ("track", "ramp"):
        if any(op.name == "audio-fx" and flag in options(op.args) for op, _, _ in t.pins):
            reasons.append(f"audio-fx {flag}= requires FFmpeg")
    cuts = {s.id for s in t.shots}
    if any(op.name in ("music", "sfx") and options(op.args).keys() & {"cue", "fade", "gain"} for op, _, _ in t.pins):
        reasons.append("music or sfx processing requires FFmpeg")
    if any(op.name in ("text", "hook") and options(op.args).get("depth") == "behind" for op, _, _ in t.pins):
        reasons.append("behind text/hook")
    # The match layer only identifies who set the gain. It still applies to the whole cut.
    if any(op.name == "audio-fx" and (op.args[0] not in cuts or op.args[2:] not in ((), ("layer=match",))) for op, _, _ in t.pins):
        reasons.append("audio-fx gain")
    layout = _layout(t)
    layouts = [op for op, _, _ in t.pins if op.name == "layout"]
    if layout.startswith("inset") or any(op.args[1].startswith("inset") for op in layouts):
        reasons.append("webcam inset requires FFmpeg")
    if any(float(options(op.args).get("zoom", "1")) > 1 or options(op.args).get("mirror") == "on" for op in layouts):
        reasons.append("webcam crop or mirror requires FFmpeg")
    if any(span.outgoing for span in audio_plan(t)):
        reasons.append("system audio blend requires FFmpeg")
    if layout not in KLIPPT_LAYOUTS or any(op.name == "layout" and (lo or hi != t.frames) for op, lo, hi in t.pins):
        reasons.append("unsupported or changing layout")
    # ve-render's fullscreen mode enlarges the screen recording. camera and full mean the webcam.
    if any(op.name == "cam" and op.args[1] not in ("fullscreen", "emphasis") for op, _, _ in t.pins):
        reasons.append("unsupported cam mode")
    has_text = any(op.name in ("text", "hook") for op, _, _ in t.pins)
    if has_text and layout != "screen":
        reasons.append("text/hook parity requires full-frame screen layout")
    elapsed = 0.0
    c = t.doc.canvas
    for s in t.shots:
        screen = t.tracks(s)[0]
        if not screen.width or not screen.height:
            reasons.append(f"{s.id}: audio-only source")
        elif has_text and abs(screen.width / screen.height - c.width / c.height) > 0.02:
            reasons.append(f"{s.id}: text/hook aspect differs from canvas")
        # Rust accumulates source durations and rounds up with 1 ms slack.
        # v2 rounds each cut independently. Never shift later pins by a frame.
        elapsed += (s.end_s - s.start_s) / s.speed
        if ceil((elapsed - 0.001) * t.fps) != s.end_frame:
            reasons.append(f"{s.id}: cumulative frame rounding differs")
        if abs(s.audio_start_s - s.start_frame / t.fps) > 1e-4 or abs(s.audio_end_s - s.end_frame / t.fps) > 1e-4:
            reasons.append(f"{s.id}: J/L-cut audio")
        # microphonePath cannot encode independent offsets/system tracks, and
        # output-time overlays do not follow source speed or track selection.
        audio = audio_sources(t, s)
        if len(audio) == 1 and audio[0].role == "dialogue" and s.speed == 1:
            continue
        if any(src.id != s.source for src in audio):
            reasons.append(f"{s.id}: separate audio tracks")
    return reasons


def _needs_font_fallback(text: str) -> bool:
    return any(ord(c) > 0x2FFF or (not c.isascii() and category(c) in ("So", "Sm")) for c in text)


def needs_klippt(t: CompiledTimeline) -> bool:
    """True when FFmpeg would draw it worse.

    FFmpeg jumps to a zoom in one frame, draws no webcam for two cam modes, and draws each text with one font, so
    emoji become empty boxes and East Asian text can lose its bold.
    """
    return any(prefers_native(op) for op, _, _ in t.pins)


def prefers_native(op: Op) -> bool:
    return (
        op.name == "zoom"
        or (op.name == "cam" and len(op.args) > 1 and op.args[1] in ("fullscreen", "emphasis"))
        or (op.name in ("text", "hook") and _needs_font_fallback(text_content(op)))
    )


def text_height(lines: int, width: int, height: int) -> float:
    """Bottom-aligned box, tall enough for each 1.4 em line at the shared font size."""
    return min(1.0, max(0.4, lines * 1.4 * width / (18 * height)))


def overlapping_pins(pins: Sequence[tuple[Op, int, int]], spans: Iterable[tuple[int, int]]) -> Iterator[tuple[tuple[Op, int, int], ...]]:
    """Sweep by start frame, but yield overlaps in framing order, including duplicates."""
    if not pins:
        yield from (() for _ in spans)
        return
    entering = sorted(range(len(pins)), key=lambda i: pins[i][1])
    active: list[int] = []
    pos = previous = 0
    for start, end in spans:
        if start < previous:  # A caller can request shots out of order.
            pos = 0
            active.clear()
        previous = end
        active = [i for i in active if pins[i][2] > start]
        while pos < len(entering) and pins[entering[pos]][1] < end:
            i = entering[pos]
            pos += 1
            if pins[i][2] > start:
                active.append(i)
        active.sort()
        yield tuple(pins[i] for i in active)


def compile_scene(
    compiled: CompiledTimeline,
    proxy: bool = False,
    *,
    layout_text: Callable[[str], tuple[list[str], str]] | None = None,
    audio_only: bool = False,
    still_frame: int | None = None,
) -> dict[str, object]:
    t = compiled
    if reasons := klippt_unsupported(t):
        raise BackendUnavailable(", ".join(reasons), FALLBACK)
    c = t.doc.canvas
    clips: list[dict[str, object]] = []
    zooms: list[dict[str, object]] = []
    cameras: list[dict[str, object]] = []
    speeds: list[dict[str, object]] = []
    annotations: list[dict[str, object]] = []
    overlays: list[dict[str, object]] = []
    gains_db: dict[str, float] = {}
    for op, _, _ in t.pins:
        if op.name == "audio-fx":
            gains_db[op.args[0]] = gains_db.get(op.args[0], 0.0) + gain_db(op)
    gains = {cut_id: 10 ** (db / 20) for cut_id, db in gains_db.items()}
    # Keep neighbouring frames for cumulative source-time rounding at caption boundaries.
    # Zoom and camera motion can depend on regions outside the requested frame.
    regions = [
        (op, lo, hi)
        for op, lo, hi in t.pins
        if not audio_only
        and (op.name in ("zoom", "cam") or (op.name in ("text", "hook") and (still_frame is None or lo - 1 <= still_frame <= hi)))
    ]
    by_shot = overlapping_pins(regions, ((s.start_frame, s.end_frame) for s in t.shots))
    for i, (s, active) in enumerate(zip(t.shots, by_shot, strict=True)):
        tracks = t.tracks(s)
        screen = tracks[0]
        cam = next((x for x in tracks[1:] if x.role == "camera"), None)
        offset = screen.offset_s
        first, last = s.start_s - offset, s.end_s - offset
        clips.append(
            dict(
                screenPath=screen.media,
                webcamPath=cam.media if cam else "",
                sourceStartSec=first,
                sourceEndSec=last,
                webcamOffsetSec=cam.offset_s - offset if cam else 0,
                hasAudio=screen.audio,
                muted=not screen.audio,
            )
        )
        audio = audio_sources(t, s)
        if audio and audio[0].role == "dialogue":
            clips[-1].update(hasAudio=False, muted=True)
            src = audio[0]
            begin, end, seek = audio_window(s, src, t.fps, s.start_frame / t.fps, s.end_frame / t.fps)
            if begin < end:
                overlays.append(
                    dict(
                        id=f"dialogue-{s.id}",
                        sourcePath=src.media,
                        startSec=begin,
                        endSec=end,
                        sourceOffsetSec=seek,
                        gain=gains.get(s.id, 1),
                        fadeInSec=0,
                        fadeOutSec=0,
                    )
                )
        elif s.id in gains:
            clips[-1]["volume"] = gains[s.id]
        if s.speed != 1:
            speeds.append(dict(clipIndex=i, startSec=first, endSec=last, speed=s.speed))
        for op, lo, hi in active:
            region = dict(
                clipIndex=i, startSec=max(first, s.source_at(lo, t.fps) - offset), endSec=min(last, s.source_at(hi, t.fps) - offset)
            )
            if op.name == "zoom":
                fx, fy = focus(op)
                zooms.append(
                    dict(
                        **region,
                        id=op.id,
                        scale=float(op.args[1]),
                        focusX=fx,
                        focusY=fy,
                        focusMode="auto" if zoom_follow(op) == "cursor" else "manual",
                        motionStyle=zoom_ease(op),
                    )
                )
            elif op.name == "cam" and cam:
                cameras.append(dict(**region, mode="emphasis" if op.args[1] == "emphasis" else "fullscreen"))
            elif op.name in ("text", "hook"):
                content = text_content(op)
                lines, family = layout_text(content) if layout_text else (content.split("\n"), "sans-serif")
                height = text_height(len(lines), c.width, c.height)
                annotations.append(
                    dict(
                        **region,
                        id=op.id,
                        kind="text",
                        x=0.05,
                        # ve-render centres the text in this box and cuts off what does not fit.
                        y=1 - height,
                        w=0.9,
                        h=height,
                        text=dict(
                            content="\n".join(lines),
                            color="#ffffff",
                            backgroundColor="#00000000",
                            fontSizeRel=c.width / (18 * c.height),
                            fontFamily=family,
                            fontWeight="bold",
                            fontStyle="normal",
                            textDecoration="none",
                            textAlign="center",
                        ),
                    )
                )
    for op, lo, hi in t.pins:
        if op.name in ("music", "sfx"):
            name = op.args[1]
            asset = t.doc.assets.get(name)
            overlays.append(
                dict(
                    id=op.id or f"audio-{len(overlays)}",
                    sourcePath=asset.path if asset else name,
                    startSec=lo / t.fps,
                    endSec=hi / t.fps,
                    sourceOffsetSec=0,
                    gain=1,
                    fadeInSec=0,
                    fadeOutSec=0,
                )
            )
    has_cam = any(x["webcamPath"] for x in clips)
    layout_name = _layout(t)
    is_split = layout_name == "split" and has_cam
    preset = "vertical-stack" if is_split else "no-webcam"
    layout_obj: dict[str, object] = dict(
        preset=preset,
        webcamSize=1,
        webcamShape="rectangle",
        webcamMirror=False,
        webcamPosition=None,
        webcamReactiveZoom=False,
        screenRect=dict(x=0.0, y=0.0, width=1.0, height=0.5 if is_split else 1.0),
        webcamRect=dict(x=0.0, y=0.5, width=1.0, height=0.5) if is_split else None,
        screenRadiusFrac=0.0,
        webcamRadiusFrac=0.0,
        screenCover=is_split,
    )
    return dict(
        clips=clips,
        layout=layout_obj,
        effects=dict(padding=0, blur=False, shadow=0, roundnessFrac=0, motionBlur=0),
        background=dict(kind="color", color="#000000"),
        zoomRegions=zooms,
        cameraFullscreenRegions=cameras,
        speedRegions=speeds,
        annotations=annotations,
        audioOverlays=overlays,
        cursor=dict(show=False, size=1, smoothing=0, motionBlur=0, clickBounce=0, clipToBounds=True, theme="default"),
        cropByClip=[None] * len(clips),
        output=dict(
            width=max(2, c.width // 4 * 2) if proxy else c.width, height=max(2, c.height // 4 * 2) if proxy else c.height, fps=c.fps_num
        ),
    )
