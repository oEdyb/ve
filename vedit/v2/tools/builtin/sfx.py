import os
import shlex
import shutil
from pathlib import Path

from vedit import media
from vedit.v2.core.schema import Refused
from vedit.v2.probe import probe
from vedit.v2.tools.registry import ParamSpec, Result, ToolCtx, ToolSpec


def run(ctx: ToolCtx, params: dict[str, str]) -> Result:
    limit = params.get("limit", "8")
    if not limit.isdecimal() or len(limit) > 3 or not 1 <= int(limit) <= 100:
        raise Refused("Expected limit from 1 to 100", "ve run sfx limit=8")
    env_dir = os.environ.get("VE_SFX_DIR")
    root = Path(env_dir).expanduser() if env_dir else Path.home() / "dev/sfx-library"
    if not root.is_dir():
        raise Refused(
            f"SFX library not found at {root}. Set VE_SFX_DIR to your local sound effects folder.",
            "export VE_SFX_DIR=/path/to/sfx && ve run sfx limit=8",
        )
    query = params.get("query", params.get("job", "")).lower().split()
    found: list[Path] = []
    for path in sorted(root.rglob("*")):
        if (
            path.name.startswith(".")
            or path.suffix.lower() not in (".wav", ".mp3")
            or not all(q in str(path.relative_to(root)).lower() for q in query)
        ):
            continue
        found.append(path)
        if len(found) >= int(limit):
            break
    # Each probe is a short process, so a few run at once. Results and the first error keep match order.
    durations = media.parallel(lambda path: float(str(probe(path).format["duration"])), found)
    matches: list[dict[str, object]] = []
    for path, duration in zip(found, durations, strict=True):
        op = shlex.join(["sfx", params.get("target", "0s"), str(path)])
        item: dict[str, object] = dict(path=str(path), duration_s=duration, command=shlex.join(["ve", "do", op]))
        if params.get("describe") == "true" and shutil.which("earshot"):
            item["description"] = media.run(["earshot", "describe", path]).stdout.decode()
        matches.append(item)
    return Result(dict(matches=matches))


TOOL = ToolSpec(
    "sfx",
    "Search local free sounds",
    {k: ParamSpec(v) for k, v in dict(job="job", query="keywords", target="pin", describe="true for earshot", limit="8").items()},
    run,
    effects=(),
)
