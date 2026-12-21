import contextlib
import shlex
import sys
from argparse import Namespace
from fractions import Fraction
from pathlib import Path

import msgspec
from msgspec.structs import replace

from vedit import media
from vedit.v2.core.schema import Conflict, HardCheck, Op

from .arguments import Help, parse
from .cache import Cache
from .core.ops import apply_ops, parse_op, versioned
from .core.otio import to_otio
from .core.schema import BackendUnavailable, Finding, ProjectDoc, Refused, VersionPatch, transition
from .core.swarm import check_merge, check_scope, integrate, items
from .core.timeline import compile_timeline
from .ingest import ingest_handoff, ingest_media, read_words
from .play import serve
from .probe import grid, probe
from .render import render
from .store import atomic, load, locked, save, undo
from .tools.registry import Result, ToolCtx, discover
from .views import inspect_view, show


def success(doc: ProjectDoc, data: object, version: str | None = None, extra: tuple[Finding, ...] = ()) -> dict[str, object]:
    t = compile_timeline(doc, read_words(doc), version)
    missing = [
        Finding("MISSING_SOURCE", "hard", s.id, s.media, "ve show status") for s in doc.sources.values() if not Path(s.media).is_file()
    ]
    return dict(
        ok=True,
        rev=doc.rev,
        state=doc.state,
        data=data,
        findings=[*extra, *t.findings, *missing][:5],
        findings_total=len(t.findings) + len(missing) + len(extra),
        next="ve show findings" if t.findings or missing else "ve show status",
    )


def initialize(args: Namespace) -> dict[str, object]:
    root: Path = args.project.resolve()
    if (root / "ve.json").exists():
        raise Refused("Already initialized", "ve show status")
    paths: list[Path] = args.sources
    path = paths[0]
    if path.is_dir():
        path = path / "handoff.json"
    script = args.script.read_text() if args.script else None
    if path.name == "handoff.json":
        if len(paths) != 1:
            raise Refused("Expected one handoff", "ve init handoff.json")
        doc = ingest_handoff(path, root, args.preset, args.clean)
    else:
        doc = ingest_media(paths, root, args.preset)
    if script is not None:
        doc = replace(doc, over={**doc.over, "script": script.splitlines()})
        save(root, doc)
    return success(doc, dict(project=str(root)))


def edit(root: Path, doc: ProjectDoc, args: Namespace) -> dict[str, object]:
    lines: list[str] = args.ops
    if not lines:
        if sys.stdin.isatty():
            raise Refused("Missing operations", "ve do --help")
        lines = sys.stdin.read().splitlines()
    ops = tuple(parse_op(line) for line in lines if line.strip())
    if not ops:
        raise Refused("Empty batch", "ve show schema")
    return write(root, doc, args, Result({}, ops))


def write(root: Path, doc: ProjectDoc, args: Namespace, result: Result, issues: tuple[Finding, ...] = ()) -> dict[str, object]:
    alt: str | None = getattr(args, "alt", None)
    ops = tuple(replace(o, by=args.by or o.by) for o in result.ops)
    words = read_words(doc)
    data = result.data.copy()
    if args.rev is not None and args.rev != doc.rev:
        try:
            head = versioned(doc, alt)
            base = versioned(load(root, args.rev), alt)
        except Refused as e:
            raise Conflict(f"Unavailable revision {args.rev}", "ve show status") from e
        check_merge(base, head, ops, result.assets, words)
        data["merged_from"] = args.rev
    else:
        head = versioned(doc, alt)
    if any(o.name in ("merge", "promote") for o in ops):
        if args.scope:
            raise Refused("Out of scope: branch operation", "ve do --help")
        if alt or len(ops) != 1:
            raise Refused("Use a standalone branch operation on main", "ve do --help")
        updated, changes = integrate(doc, ops[0], words)
    else:
        updated, changes = apply_ops(head, ops, alt + ":" if alt else "")
    if args.scope:
        check_scope(args.scope, ops, compile_timeline(head, words), compile_timeline(updated, words), words, result.assets)
    if alt and not changes:
        updated = doc
    elif alt:
        updated = replace(
            doc, rev=updated.rev, parent_rev=None, state=updated.state, versions={**doc.versions, alt: VersionPatch(doc.versions[alt].ops + ops)}
        )
    if any(doc.assets.get(k) != v for k, v in result.assets.items()):
        updated = replace(
            updated, assets={**doc.assets, **result.assets}, state=transition(doc.state, "edit"), rev=doc.rev + 1, parent_rev=None
        )
    data.update(changes=changes[:100], changes_total=len(changes))
    response = preview(doc, updated, data, args, issues)
    if updated != doc and not args.dry:
        save(root, updated)
    return response


def preview(
    doc: ProjectDoc, updated: ProjectDoc, data: dict[str, object], args: Namespace, extra: tuple[Finding, ...] = ()
) -> dict[str, object]:
    data["dry"] = args.dry
    if args.dry:
        data["would_rev"] = updated.rev
    result = success(updated, data, getattr(args, "alt", None), extra)
    if args.dry:
        result.update(rev=doc.rev, state=doc.state)
    return result


def run_tool(root: Path, doc: ProjectDoc, args: Namespace) -> dict[str, object]:
    issues: list[Finding] = []
    tool = discover(root, args.trust_project_tools, issues).get(args.name)
    if not tool:
        raise Refused("Unknown tool", "ve tools")
    params: dict[str, str] = {}
    for pair in args.params:
        key, sep, value = pair.partition("=")
        if not sep or not value or key not in tool.params or key in params:
            raise Refused(f"Invalid parameter {pair}, expected key=value", "ve tools")
        params[key] = value
    for key, spec in tool.params.items():
        if spec.required and key not in params:
            raise Refused(f"Missing required parameter {key}", "ve tools")
    result = tool.run(ToolCtx(root, args.dry, doc, compile_timeline(doc, read_words(doc))), params)
    if not isinstance(result, Result):
        return preview(doc, doc, dict(result=result), args, tuple(issues))
    ops = tuple(replace(parse_op(shlex.join([o.name, *o.args])), by=o.by) for o in result.ops)
    return write(root, doc, args, Result(result.data, ops, result.assets), tuple(issues))


def dispatch(args: Namespace) -> dict[str, object]:
    root = args.project.resolve()
    with contextlib.ExitStack() as stack:
        if args.verb in ("init", "do", "undo", "run", "render", "export", "check"):
            stack.enter_context(locked(root))
        # Init inputs are caller-relative. Stored layer paths are project-relative.
        if args.verb != "init" and root.is_dir():
            stack.enter_context(contextlib.chdir(root))
        return execute(args, root)


def execute(args: Namespace, root: Path) -> dict[str, object]:
    verb = args.verb
    if verb == "init":
        return initialize(args)
    if verb == "tools":
        issues: list[Finding] = []
        tools = discover(root, args.trust_project_tools, issues)
        return success(
            load(root) if (root / "ve.json").exists() else ProjectDoc(),
            dict(
                tools=[dict(name=t.name, summary=t.summary, params=t.params) for t in tools.values()][:100],
                total=len(tools),
                truncated=len(tools) > 100,
            ),
            extra=tuple(issues),
        )
    doc = load(root)
    if verb in ("do", "run") and args.rev is not None and args.rev != doc.rev:
        if not args.merge:
            raise Refused("Stale revision", "ve show status")
        if not 0 <= args.rev < doc.rev or not (root / f".ve/history/r{args.rev}.json").is_file():
            raise Conflict(f"Unavailable revision {args.rev}", "ve show status")
    if verb == "do":
        return edit(root, doc, args)
    if verb == "undo":
        if args.by:
            ops = [Op("remove", (key,)) for key, o in items(doc).items() if o.by == args.by]
            if not ops:
                raise Refused(f"No track ops by {args.by}", "ve show tracks")
            updated, _ = apply_ops(doc, ops)
            save(root, updated)
            return success(updated, dict(by=args.by, removed=len(ops)))
        return success(undo(root, args.to), dict(undone=doc.rev))
    if verb == "run":
        return run_tool(root, doc, args)
    if verb == "cache":
        cache = Cache(root)
        data: dict[str, object] = dict(cache.status())
        if args.mode == "gc":
            import hashlib
            import shutil

            removed = cache.evict_lru(int(args.max_gb * 1e9))
            fp = hashlib.sha256((root / "ve.json").read_bytes()).hexdigest()[:12]
            play_dir = root / ".ve/play"
            if play_dir.is_dir():
                for child in sorted(play_dir.iterdir()):
                    if fp not in child.name:
                        shutil.rmtree(child, ignore_errors=True) if child.is_dir() else child.unlink(missing_ok=True)
                        removed.append(f"play/{child.name}")
            inspect_dir = root / ".ve/inspect"
            if inspect_dir.is_dir():
                for child in sorted(inspect_dir.iterdir()):
                    shutil.rmtree(child, ignore_errors=True) if child.is_dir() else child.unlink(missing_ok=True)
                    removed.append(f"inspect/{child.name}")
            data = dict(removed=removed[:100], removed_total=len(removed), **cache.status())
        if args.mode == "verify":
            invalid = cache.verify()
            data.update(invalid=invalid[:100], invalid_total=len(invalid))
        return success(doc, data)
    words = read_words(doc)
    t = compile_timeline(doc, words, args.alt)
    if verb == "show":
        return success(doc, show(t, args, words, root), args.alt)
    if verb in ("look", "listen"):
        return success(doc, inspect_view(t, args, root / ".ve/inspect"), args.alt)
    if any(f.sev == "hard" for f in t.findings):
        raise HardCheck("Hard findings", "ve show findings")
    if verb == "check":
        if any(not Path(s.media).is_file() for s in doc.sources.values()):
            raise HardCheck("Missing media", "ve show status")
        data = dict(final=args.final, render_verified=False)
        receipt = root / ".ve/last_render.json"
        if args.final and receipt.exists():
            record = msgspec.json.decode(receipt.read_bytes(), type=dict[str, object])
            path = Path(str(record["path"]))
            if record.get("proxy"):
                raise HardCheck("Proxy render cannot pass final check", "ve render --final")
            if record["rev"] != doc.rev or record.get("alt") != args.alt or not path.is_file():
                raise HardCheck("Stale or missing render", "ve render --final")
            try:
                streams = probe(path).streams
            except media.ToolFailed as exc:
                raise HardCheck("Unreadable render", "ve render --final") from exc
            video = next((v for v in streams if v.codec_type == "video"), None)
            try:
                valid = (
                    video is not None
                    and video.width == t.doc.canvas.width
                    and video.height == t.doc.canvas.height
                    and grid(path, video) == (t.frames, False)
                    and Fraction(video.r_frame_rate) == Fraction(t.doc.canvas.fps_num, t.doc.canvas.fps_den)
                )
            except (media.ToolFailed, Refused):
                valid = False
            if not valid or not any(v.codec_type == "audio" for v in streams):
                raise HardCheck("Invalid rendered streams or frames", "ve render --final")
            try:
                lufs, peak = media.loudness(path)
            except IndexError as e:
                raise HardCheck("Silent render", "ve listen at 0s") from e
            if lufs <= -70 or peak > 0:
                raise HardCheck("Silent or clipping render", "ve listen at 0s")
            data.update(render_verified=True, frames=t.frames, lufs=lufs, peak_dbfs=peak)
        return success(doc, data, args.alt)
    otio = verb == "export" and args.mode == "otio"
    out: Path = (
        root / args.out
        if args.out
        else root / ("timeline.otio" if otio else "proxy.mp4" if verb == "render" and args.proxy else "render.mp4")
    )
    if out.suffix.lower() != (".otio" if otio else ".mp4"):
        raise Refused("Unexpected output extension", "ve render --help")
    if otio:
        atomic(out, to_otio(t, t.findings))
    else:
        render(t, out, getattr(args, "proxy", False), getattr(args, "codec", "h264"), getattr(args, "backend", "auto"))
        if verb == "render":
            atomic(root / ".ve/last_render.json", dict(rev=doc.rev, path=str(out.resolve()), alt=args.alt, proxy=args.proxy))
    return success(doc, dict(path=str(out)), args.alt)


def main() -> int:
    code = 0
    try:
        args = parse()
        if args.verb == "play":
            serve(args.project.resolve(), args.port, args.alt)
            return 0
        with contextlib.redirect_stdout(sys.stderr):
            result = dispatch(args)
        payload = msgspec.json.encode(result)
    except Help as e:
        payload = msgspec.json.encode(
            dict(ok=True, rev=0, state="empty", data=dict(help=str(e)), findings=[], findings_total=0, next="ve init --help")
        )
    except Refused as e:
        code = 4 if isinstance(e, HardCheck) else 3 if isinstance(e, BackendUnavailable) else 2
        payload = msgspec.json.encode(
            dict(
                ok=False,
                code="CONFLICT" if isinstance(e, Conflict) else {2: "REFUSED", 3: "MISSING_MEDIA_OR_BACKEND", 4: "HARD_CHECK"}[code],
                error=str(e),
                fix=e.fix,
            )
        )
    except Exception as e:
        code = 1
        payload = msgspec.json.encode(dict(ok=False, code="INTERNAL", error=f"{type(e).__name__}: {e}", fix="Report bug or inspect stderr"))
    print(payload.decode())
    return code


if __name__ == "__main__":
    sys.exit(main())
