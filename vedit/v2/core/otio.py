from collections.abc import Sequence
from urllib.parse import quote

from .schema import Finding
from .timeline import CompiledTimeline, audio_sources


def to_otio(compiled: CompiledTimeline, findings: Sequence[Finding] = ()) -> dict[str, object]:
    fps = compiled.fps

    def time(n: float) -> dict[str, object]:
        return dict(OTIO_SCHEMA="RationalTime.1", value=n, rate=fps)

    def span(a: float, n: float) -> dict[str, object]:
        return dict(OTIO_SCHEMA="TimeRange.1", start_time=time(a), duration=time(n))

    def node(schema: str, name: str = "", **kwargs: object) -> dict[str, object]:
        return {"OTIO_SCHEMA": schema + ".1", "name": name, "effects": [], "markers": [], "metadata": {}, "source_range": None, **kwargs}

    by_cut: dict[str, list[Finding]] = {}
    for finding in findings:
        by_cut.setdefault(finding.at, []).append(finding)

    tracks: list[dict[str, object]] = []
    for role in ("screen", "camera", "dialogue", "microphone", "system", "audio"):
        video = role in ("screen", "camera")
        lanes: list[list[dict[str, object]]] = []
        ends: list[int] = []
        for shot in compiled.shots:
            sources = compiled.tracks(shot) if video else audio_sources(compiled, shot)
            src = next((s for s in sources if s.role == role or (role == "audio" and s.role in ("screen", "camera"))), None)
            if not src or (video and not src.width):
                continue
            lo = shot.start_frame if video else round(shot.audio_start_s * fps)
            hi = shot.end_frame if video else round(shot.audio_end_s * fps)
            origin = shot.start_frame + (src.offset_s - shot.start_s) * fps / shot.speed
            lo = max(lo, round(origin))
            hi = min(hi, round(origin + src.duration_s * fps / shot.speed))
            if hi <= lo:
                continue
            lane = next((i for i, end in enumerate(ends) if end <= lo), len(ends))
            if lane == len(ends):
                lanes.append([])
                ends.append(0)
            items = lanes[lane]
            if ends[lane] < lo:
                items.append(node("Gap", source_range=span(0, lo - ends[lane])))
            ends[lane] = hi
            start = max(0, (shot.source_at(lo, fps) - src.offset_s) * fps)
            total = src.duration_s * fps
            length = hi - lo
            markers = [
                dict(
                    OTIO_SCHEMA="Marker.2",
                    name=f.code,
                    color="RED" if f.sev == "hard" else "YELLOW",
                    comment=f.msg,
                    marked_range=span(start, 1),
                    metadata={"Resolve_OTIO": {"Keywords": [], "Note": f.msg}},
                )
                for f in (by_cut.get(shot.id, ()) if role == "screen" else ())
            ]
            url = "file://" + quote(src.media) if src.media.startswith("/") else src.media
            ref = dict(OTIO_SCHEMA="ExternalReference.1", target_url=url, available_range=span(0, total), metadata={})
            items.append(
                node(
                    "Clip",
                    shot.id,
                    OTIO_SCHEMA="Clip.2",
                    source_range=span(start, length),
                    effects=[]
                    if shot.speed == 1
                    else [
                        dict(
                            OTIO_SCHEMA="LinearTimeWarp.1",
                            name="Speed",
                            effect_name="LinearTimeWarp",
                            time_scalar=shot.speed,
                            metadata={},
                        )
                    ],
                    media_references={"DEFAULT_MEDIA": ref},
                    active_media_reference_key="DEFAULT_MEDIA",
                    markers=markers,
                )
            )
        for i, items in enumerate(lanes):
            if ends[i] < compiled.frames:
                items.append(node("Gap", source_range=span(0, compiled.frames - ends[i])))
            tracks.append(node("Track", role if not i else f"{role} {i + 1}", children=items, kind="Video" if video else "Audio"))
    return dict(OTIO_SCHEMA="Timeline.1", name="ve", metadata={}, global_start_time=time(0), tracks=node("Stack", children=tracks))
