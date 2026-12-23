import math
import runpy
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from vedit.v2.core.schema import AssetItem, Finding, Op, ProjectDoc, Refused
from vedit.v2.core.timeline import CompiledTimeline


@dataclass(frozen=True)
class Result:
    data: dict[str, object]
    ops: tuple[Op, ...] = ()
    assets: dict[str, AssetItem] = field(default_factory=dict[str, AssetItem])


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


@dataclass(frozen=True)
class ToolSpec:
    name: str
    summary: str
    params: dict[str, ParamSpec]
    run: Callable[[ToolCtx, dict[str, str]], object]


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
                tools[tool.name] = tool
            except (Exception, SystemExit) as exc:
                if findings is not None:
                    findings.append(Finding("BROKEN_TOOL", "advisory", str(path), str(exc)[:300], "ve tools"))
    return tools


def valid_param(value: object) -> bool:
    return isinstance(value, ParamSpec)


def number(params: dict[str, str], key: str, default: float) -> float:
    try:
        value = float(params.get(key, default))
        if math.isfinite(value):
            return value
    except ValueError:
        pass
    raise Refused(f"Expected finite number for {key}", "ve tools")
