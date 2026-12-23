import re
from typing import Literal

import msgspec

ProjectState = Literal["empty", "ingested", "edited", "rendered"]
Preset = Literal["short", "split", "youtube"]


class Refused(ValueError):
    def __init__(self, message: str, fix: str):
        super().__init__(message)
        self.fix = fix


def valid_agent(value: str) -> str:
    if not re.fullmatch(r"[\w.-]+", value):
        raise Refused("Invalid agent", "ve --help")
    return value


def clean_msg(value: str) -> str:
    if len(value.strip()) > 240:
        raise Refused("Message exceeds 240 characters", "Shorten --msg to 240 characters")
    if re.search(r"[\x00-\x1f\x7f-\x9f\u2028\u2029]", value):
        raise Refused("Expected a single-line message of at most 240 characters", "ve do --help")
    return value.strip()


def transition(current: ProjectState, event: str) -> ProjectState:
    if current == "empty" and event == "ingest":
        return "ingested"
    if current != "empty":
        if event == "edit":
            return "edited"
        if event == "render":
            return "rendered"
    raise Refused(f"Cannot {event} from {current}", "ve init --help")


class Canvas(msgspec.Struct, frozen=True):
    width: int = 1080
    height: int = 1920
    fps_num: int = 30
    fps_den: int = 1

    @property
    def fps(self) -> float:
        return self.fps_num / self.fps_den


class SourceTrack(msgspec.Struct, frozen=True):
    id: str
    role: str
    path: str
    normalized_path: str | None = None
    words_path: str | None = None
    offset_s: float = 0
    fps_num: int = 0
    fps_den: int = 1
    frames: int = 0
    width: int = 0
    height: int = 0
    duration_s: float = 0
    sha256: str = ""
    vfr_normalized: bool = False
    group: str = ""
    audio: bool = False
    index_path: str | None = None

    @property
    def media(self) -> str:
        return self.normalized_path or self.path


class Pin(msgspec.Struct, frozen=True):
    kind: str
    value: str

    def __str__(self) -> str:
        return self.value


PIN_PATTERNS = {
    "word": r"c\d+\.\d+[<>]?",
    "line": r"L[1-9]\d*",
    "frame": r"f\d+",
    "time": r"\d+(?:\.\d+)?s",
    "source": r"[\w.-]+@(?:f\d+|\d+(?:\.\d+)?s)",
}
POINT = "(?:" + "|".join(PIN_PATTERNS.values()) + ")"
RANGE = re.compile(f"({POINT})-({POINT})")


def parse_pin(value: str) -> Pin:
    for kind, pattern in PIN_PATTERNS.items():
        if re.fullmatch(pattern, value):
            return Pin(kind, value)
    if RANGE.fullmatch(value):
        return Pin("range", value)
    raise Refused(f"Invalid pin {value}", "ve show schema")


def format_pin(pin: Pin) -> str:
    return str(pin)


class CutItem(msgspec.Struct, frozen=True):
    id: str
    source: str
    start: str
    end: str
    dialogue_offset_s: float | None = None
    speed: float = 1.0
    audio_lead_s: float = 0.0
    audio_trail_s: float = 0.0
    by: str = ""


class Op(msgspec.Struct, frozen=True):
    name: str
    args: tuple[str, ...]
    id: str = ""
    by: str = ""
    framing_order: int = 0


class Tracks(msgspec.Struct, frozen=True):
    layouts: tuple[Op, ...] = ()
    overlays: tuple[Op, ...] = ()
    zooms: tuple[Op, ...] = ()
    cam_modes: tuple[Op, ...] = ()
    texts: tuple[Op, ...] = ()
    sfx: tuple[Op, ...] = ()
    music: tuple[Op, ...] = ()
    audio_fx: tuple[Op, ...] = ()
    transitions: tuple[Op, ...] = ()


class AssetItem(msgspec.Struct, frozen=True):
    path: str
    kind: str
    sha256: str
    span: str = ""
    fingerprint: str = ""


class VersionPatch(msgspec.Struct, frozen=True):
    ops: tuple[Op, ...] = ()


class AcceptedFinding(msgspec.Struct, frozen=True):
    code: str
    at: str
    fingerprint: str = ""


class Finding(msgspec.Struct, frozen=True):
    code: str
    sev: Literal["hard", "advisory"]
    at: str
    msg: str
    fix: str
    look: str | None = None


class CommitInfo(msgspec.Struct, frozen=True, omit_defaults=True):
    kind: Literal["init", "do", "run", "undo", "undo_by", "merge", "promote"]
    at: str
    by: str = ""
    msg: str = ""
    alt: str | None = None
    tool: str = ""
    ops: tuple[str, ...] = ()
    merged_from: int | None = None
    restores: int | None = None
    removed_by: str = ""


class ReviewSpan(msgspec.Struct, frozen=True):
    source: str
    start_s: float
    end_s: float
    roles: tuple[str, ...] = ()


class Section(msgspec.Struct, frozen=True):
    name: str
    title: str = ""
    spans: tuple[str, ...] = ()
    sources: tuple[ReviewSpan, ...] = ()
    promise: str = ""


class Beat(msgspec.Struct, frozen=True):
    id: str
    target: str
    note: str
    role: Literal["moment", "setup", "payoff", "reversal", "reaction", "verdict"] = "moment"
    after: str = ""
    by: str = ""


class ProjectDoc(msgspec.Struct, frozen=True):
    v: int = 1
    rev: int = 0
    parent_rev: int | None = None
    next_id: int = 1
    counters: dict[str, int] = {}
    state: ProjectState = "empty"
    preset: Preset = "short"
    canvas: Canvas = Canvas()
    over: dict[str, object] = {}
    sources: dict[str, SourceTrack] = {}
    cuts: tuple[CutItem, ...] = ()
    tracks: Tracks = Tracks()
    assets: dict[str, AssetItem] = {}
    versions: dict[str, VersionPatch] = {}
    accepted: tuple[AcceptedFinding, ...] = ()
    commit: CommitInfo | None = None
    sections: tuple[Section, ...] = ()
    beats: tuple[Beat, ...] = ()


PRESETS: dict[Preset, ProjectDoc] = {
    "short": ProjectDoc(over={"join_room_s": 0.09, "lufs": -14.0}),
    "split": ProjectDoc(preset="split", over={"layout": "split", "lufs": -14.0}),
    "youtube": ProjectDoc(preset="youtube", canvas=Canvas(1920, 1080, 60), over={"captions": "off", "full_stop_s": 0.4, "lufs": -14.5}),
}


class Conflict(Refused):
    pass


class BackendUnavailable(Refused):
    pass


class HardCheck(Refused):
    pass
