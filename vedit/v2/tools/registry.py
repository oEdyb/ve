import math
import runpy
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, cast, get_args

from vedit.v2.core.audio import PlannedAudio
from vedit.v2.core.flow import JoinFlow, Words
from vedit.v2.core.index import SourceIndex
from vedit.v2.core.schema import AssetItem, Beat, Finding, Op, ProjectDoc, Refused, Section
from vedit.v2.core.timeline import CompiledTimeline

Effect = Literal["timeline", "assets", "index", "artifacts"]


@dataclass(frozen=True)
class Result:
    data: dict[str, object]
    ops: tuple[Op, ...] = ()
    assets: dict[str, AssetItem] = field(default_factory=dict[str, AssetItem])
    findings: tuple[Finding, ...] = ()
    artifacts: dict[str, str] = field(default_factory=dict[str, str])


@dataclass(frozen=True)
class ToolServices:
    words: Callable[[], Words]
    indexes: Callable[[], dict[str, SourceIndex]]
    planned_audio: Callable[[], tuple[PlannedAudio, ...]]
    joins: Callable[[], tuple[JoinFlow, ...]]
    sections: Callable[[], tuple[Section, ...]]
    beats: Callable[[], tuple[Beat, ...]]
    cache_dir: Callable[[], Path]


@dataclass(frozen=True)
class ParamSpec:
    help: str
    required: bool = False


@dataclass(frozen=True)
class ToolCtx:
    root: Path
    dry: bool
    doc: ProjectDoc
    compiled: CompiledTimeline
    services: ToolServices | None = None


@dataclass(frozen=True)
class ToolSpec:
    name: str
    summary: str
    params: dict[str, ParamSpec]
    run: Callable[[ToolCtx, dict[str, str]], object]
    api_version: int = 1
    kind: Literal["recipe", "analyzer", "check", "generator"] = "recipe"
    # Everything a Result may change or report. () is read-only. None is a plugin that never declared it.
    effects: tuple[Effect, ...] | None = None


def discover(root: Path, trust: bool = False, findings: list[Finding] | None = None) -> dict[str, ToolSpec]:
    tools: dict[str, ToolSpec] = {}
    for folder in (Path(__file__).parent / "builtin", Path.home() / ".config/ve/tools", root / ".ve/tools"):
        if folder == root / ".ve/tools" and not trust:
            continue
        for path in sorted(folder.glob("*.py")):
            if path.name.startswith("_"):
                continue
            try:
                tool = runpy.run_path(str(path)).get("TOOL")
                if not isinstance(tool, ToolSpec) or not callable(tool.run) or not all(valid_param(p) for p in tool.params.values()):
                    raise ValueError("Invalid TOOL")
                if tool.kind not in ("recipe", "analyzer", "check", "generator"):
                    raise ValueError(f"Invalid tool kind {tool.kind}")
                if not valid_effects(tool.effects):
                    raise ValueError(f"Invalid effects {tool.effects!r}, expected a tuple of {', '.join(get_args(Effect))}")
                if tool.kind == "check" and tool.effects and any(e != "artifacts" for e in tool.effects):
                    raise ValueError(f"Checks cannot declare mutating effects {tool.effects!r}")
                if tool.api_version != 1:
                    raise ValueError(f"Unsupported api_version {tool.api_version}")
                tools[tool.name] = tool
            except (Exception, SystemExit) as exc:
                if findings is not None:
                    findings.append(Finding("BROKEN_TOOL", "advisory", str(path), str(exc)[:300], "ve tools"))
    return tools


def valid_param(value: object) -> bool:
    return isinstance(value, ParamSpec)


def valid_effects(value: object) -> bool:
    return value is None or (isinstance(value, tuple) and all(effect in get_args(Effect) for effect in cast(tuple[object, ...], value)))


def number(params: dict[str, str], key: str, default: float) -> float:
    try:
        value = float(params.get(key, default))
        if math.isfinite(value):
            return value
    except ValueError:
        pass
    raise Refused(f"Expected finite number for {key}", "ve tools")
