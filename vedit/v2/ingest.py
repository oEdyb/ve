import re
from collections.abc import Sequence
from pathlib import Path

import msgspec
from msgspec.structs import replace

from .cache import Cache
from .core.index import SourceIndex
from .core.schema import PRESETS, CommitInfo, CutItem, Preset, ProjectDoc, Refused, SourceTrack, transition
from .core.timeline import WordTiming
from .probe import track
from .store import atomic, now_utc, save


class Audio(msgspec.Struct):
    role: str
    file: str
    offsetSec: float = 0


class MediaFile(msgspec.Struct):
    file: str
    offsetSec: float = 0
    audio: tuple[Audio, ...] = ()


class Take(msgspec.Struct):
    assetId: str
    screen: MediaFile
    camera: MediaFile | None = None
    microphone: MediaFile | None = None
    system: MediaFile | None = None


class Piece(msgspec.Struct):
    assetId: str
    sourceStartSec: float = 0
    sourceEndSec: float = 0
    sourceStartFrame: int | None = None
    sourceEndFrame: int | None = None
    timelineStartFrame: int | None = None
    timelineEndFrame: int | None = None


class Edit(msgspec.Struct):
    pieces: list[Piece]


class Handoff(msgspec.Struct):
    kind: str
    version: int
    sources: list[Take]
    edit: dict[str, Edit | None]
    activeDialogue: MediaFile | None = None
    cleanDialogue: MediaFile | None = None
    timeline: dict[str, object] = {}
    transcript: dict[str, object] = {}


def _finish(root: Path, preset: Preset, sources: dict[str, SourceTrack], cuts: list[CutItem], script: list[str] | None, *, paired_audio: bool = False) -> ProjectDoc:
    doc = replace(PRESETS[preset], state=transition("empty", "ingest"), rev=1, next_id=len(cuts) + 1, sources=sources, cuts=tuple(cuts))
    if paired_audio:
        doc = replace(doc, over={**doc.over, "paired_audio": True})
    if script is not None:
        doc = replace(doc, over={**doc.over, "script": script})
    # Reject malformed handoff transcripts before publishing the first revision.
    read_words(doc)
    return save(root, doc, CommitInfo("init", now_utc()))


ROLE = re.compile(r"(screen|camera|cam|webcam|microphone|mic|system|sys|dialogue)[=:](.+)", re.I)
ALIASES = {"cam": "camera", "webcam": "camera", "mic": "microphone", "sys": "system"}
CAMERA = re.compile(r"(?:^|[_. -])(?:cam(?:era)?|webcam|facecam|selfie)(?=$|[_. 0-9-])", re.I)


def _media(raw: Path | str) -> tuple[str | None, Path]:
    path = Path(raw)
    role = None
    if not path.exists() and (match := ROLE.fullmatch(str(raw))):
        name = match[1].lower()
        role, path = ALIASES.get(name, name), Path(match[2])
    if not path.is_file():
        raise Refused(f"Missing media file: {path}", "Check the path or pass role=PATH (screen=, camera=, mic=, system=)")
    return role, path


def ingest_media(paths: Sequence[Path | str], project_dir: Path, preset: Preset, script: list[str] | None = None) -> ProjectDoc:
    files = [_media(raw) for raw in paths]
    grouped = any(role for role, _ in files)
    if not grouped and preset == "split" and len(files) == 2:
        first, second = (path for _, path in files)
        if CAMERA.search(first.stem) and not CAMERA.search(second.stem):
            first, second = second, first
        files = [("screen", first), ("camera", second)]
        grouped = True
    primary = "screen" if any(role in (None, "screen") for role, _ in files) else "camera"
    if not any((label or "screen") == primary for label, _ in files):
        raise Refused("Missing primary video track", "Include screen=PATH or camera=PATH before the audio tracks")
    cache = Cache(project_dir)
    sources: dict[str, SourceTrack] = {}
    cuts: list[CutItem] = []
    take = "c0"
    for label, path in files:
        role = label or "screen"
        if role == primary:
            take = f"c{len(cuts)}"
            key = take
        else:
            key = f"{take}.{role}"
        if key in sources:
            raise Refused(f"Duplicate {role} track: {key}", "Use one track per role or start another take with screen=PATH")
        group = take if grouped else ""
        src = track(cache, path, key, role, group=group, fps=PRESETS[preset].canvas.fps_num)
        if role in ("system", "microphone", "dialogue") and not src.audio:
            raise Refused(f"No audio in {role} track: {path}", "Use a file containing an audio stream")
        if role == "camera" and not src.width:
            raise Refused(f"No video in camera track: {path}", "Use camera=VIDEO or mic=AUDIO")
        sources[key] = src
        if role == primary:
            cuts.append(CutItem(f"k{len(cuts) + 1}", key, f"{key}@0s", f"{key}@{src.duration_s:.9f}s"))
    return _finish(project_dir, preset, sources, cuts, script, paired_audio=grouped)


def ingest_handoff(
    handoff_path: Path, project_dir: Path, preset: Preset, clean: bool = False, script: list[str] | None = None
) -> ProjectDoc:
    try:
        h = msgspec.json.decode(handoff_path.read_bytes(), type=Handoff)
        transcripts = msgspec.convert(h.transcript.get("transcripts", []), type=list[dict[str, object]])
    except msgspec.DecodeError as exc:
        raise Refused(f"Invalid handoff: {exc}", "Check handoff.json and retry ve init") from exc
    if h.kind != "klippt-source-handoff" or h.version != 4:
        raise Refused("Unsupported handoff", "ve init --help")
    edit = h.edit.get("clean" if clean else "full")
    if not edit:
        raise Refused("Missing edit", "ve init handoff.json")
    cache = Cache(project_dir)
    sources: dict[str, SourceTrack] = {}
    ids: dict[str, str] = {}
    for i, take in enumerate(h.sources):
        key = f"c{i}"
        ids[take.assetId] = key
        files: dict[str, MediaFile | Audio | None] = dict(
            screen=take.screen, camera=take.camera, microphone=take.microphone, system=take.system
        )
        for audio in take.screen.audio:
            if audio.role in ("microphone", "system") and not files.get(audio.role):
                files[audio.role] = audio
        for role, item in files.items():
            if not item:
                continue
            name = key if role == "screen" else f"{key}.{role}"
            sources[name] = track(cache, handoff_path.parent / item.file, name, role, item.offsetSec, key, PRESETS[preset].canvas.fps_num)
        matches = [tr for tr in transcripts if tr.get("assetId") == take.assetId and tr.get("words")]
        for tr in matches:
            provenance = msgspec.convert(tr.get("provenance", h.transcript.get("provenance", {})), type=dict[str, object])
            clock = str(provenance.get("clock", provenance.get("timebase", ""))).lower()
            if (
                provenance
                and clock not in ("screen", "screen-time", "screentime", "screen time", "screentimesec")
                and provenance.get("offsetSec") != 0
            ):
                raise Refused("Transcript clock differs from screen time", "ve init --help")
        if matches:
            path = project_dir.resolve() / f".ve/words/{key}.json"
            atomic(path, {**matches[0], "transcripts": matches})
            sources[key] = replace(sources[key], words_path=str(path))
    rate = float(str(h.timeline.get("frameRate", 60)))
    dialogue = (h.activeDialogue or h.cleanDialogue) if clean else None
    if dialogue:
        sources["dialogue"] = track(cache, handoff_path.parent / dialogue.file, "dialogue", "dialogue", dialogue.offsetSec)
    cuts: list[CutItem] = []
    cursor = 0.0
    for i, p in enumerate(edit.pieces):
        key = ids[p.assetId]
        a = p.sourceStartFrame / rate if p.sourceStartFrame is not None else p.sourceStartSec
        b = p.sourceEndFrame / rate if p.sourceEndFrame is not None else p.sourceEndSec
        if p.timelineStartFrame is not None:
            cursor = p.timelineStartFrame / rate
            if p.timelineEndFrame is not None and p.sourceEndFrame is None:
                b = a + p.timelineEndFrame / rate - cursor
        cuts.append(CutItem(f"k{i + 1}", key, f"{key}@{a:.9f}s", f"{key}@{b:.9f}s", dialogue_offset_s=a - cursor if dialogue else None))
        cursor += b - a
    return _finish(project_dir, preset, sources, cuts, script)


class Word(msgspec.Struct):
    startSec: float
    endSec: float
    text: str = ""
    line: int = 1


class Transcript(msgspec.Struct):
    words: list[Word]


def read_transcript(path: Path) -> list[WordTiming]:
    try:
        entries = msgspec.json.decode(path.read_bytes(), type=Transcript).words
        if any(not 0 <= w.startSec <= w.endSec < float("inf") for w in entries):
            raise ValueError
        return [WordTiming(w.startSec, w.endSec, w.text, w.line) for w in entries]
    except (OSError, ValueError, msgspec.DecodeError) as exc:
        raise Refused(f"Invalid words file {path}", "Provide JSON with words containing startSec, endSec and text") from exc


def read_words(doc: ProjectDoc) -> dict[str, list[WordTiming]]:
    return {key: read_transcript(Path(s.words_path)) for key, s in doc.sources.items() if s.words_path}


def read_index(path: Path) -> SourceIndex:
    try:
        index = msgspec.json.decode(path.read_bytes(), type=SourceIndex)
        if (
            not index.source_sha256
            or not index.producer
            or any(not (0 <= e.start < e.end < float("inf") and e.kind and 0 <= e.confidence <= 1) for e in index.events)
        ):
            raise ValueError
        return replace(index, events=tuple(e if e.roles else replace(e, roles=("screen",)) for e in index.events))
    except (OSError, ValueError, msgspec.DecodeError) as exc:
        raise Refused("Invalid source index", "Provide a v1 take_seconds manifest") from exc


def read_indexes(doc: ProjectDoc) -> dict[str, SourceIndex]:
    return {key: read_index(Path(s.index_path)) for key, s in doc.sources.items() if s.index_path}
