import argparse
import contextlib
import re
import shlex
import signal
import sys
import threading
from argparse import Namespace
from collections import Counter
from collections.abc import Callable
from fractions import Fraction
from functools import cache
from itertools import islice
from pathlib import Path
from subprocess import TimeoutExpired  # noqa: TID251 - media.run propagates this exception
from typing import cast
from uuid import uuid4

import msgspec
from msgspec.structs import replace

from vedit import media
from vedit.v2.core.schema import CommitInfo, Conflict, HardCheck, Op

from . import comments, play_cache
from .arguments import Help, parse
from .cache import Cache, file_stamp, saved_stamp
from .core.audio import planned_audio
from .core.comments import ID, Comment, find_comment
from .core.flow import analyze_joins, flow_receipt
from .core.ops import BRANCH_FIX, apply_batch, apply_ops, parse_op, versioned
from .core.otio import to_otio
from .core.review import digest, review_section, visible_indexes
from .core.schema import BackendUnavailable, Finding, ProjectDoc, Refused, VersionPatch, transition
from .core.swarm import LANES, check_merge, check_scope, integrate, items
from .core.timeline import CompiledTimeline, WordTiming, compile_timeline
from .ingest import ingest_handoff, ingest_media, read_index, read_indexes, read_transcript, read_words
from .probe import Stream, grid, probe
from .snapshot import comment_snapshot
from .store import atomic, head_header, history, load, locked, now_utc, prepare_undo, read_project_bytes, save
from .tools.registry import Result, ToolCtx, ToolServices, ToolSpec, discover
from .views import camera_findings, compare_view, inspect_view, missing_files, show, span_frames


def success(
    doc: ProjectDoc,
    data: object,
    version: str | None = None,
    extra: tuple[Finding, ...] = (),
    *,
    new_pins: frozenset[str] = frozenset(),
    compiled: CompiledTimeline | None = None,
    next_step: str | None = None,
) -> dict[str, object]:
    current = versioned(doc, version)
    t = compiled or compile_timeline(current, read_words(current), new_pins=new_pins)
    missing = missing_files(t)
    return dict(
        ok=True,
        rev=doc.rev,
        state=doc.state,
        data=data,
        findings=sorted(
            [*extra, *t.findings, *missing],
            key=lambda f: 0 if f.code in ("MUTED_SPEECH", "BROKEN_THOUGHT", "BEAT_LOST", "PAYOFF_WITHOUT_SETUP") else 1,
        )[:5],
        findings_total=len(t.findings) + len(missing) + len(extra),
        next=next_step or ("ve show findings" if t.findings or missing else "ve show status"),
    )


def initialize(args: Namespace) -> dict[str, object]:
    root: Path = args.project.resolve()
    if (root / "ve.json").exists():
        raise Refused("Already initialized", "ve show status")
    paths: list[str] = args.sources
    path = Path(paths[0])
    if path.is_dir():
        if not (path / "handoff.json").is_file():
            raise Refused(f"No handoff.json in {path}", "Pass media files or a folder containing handoff.json")
        path = path / "handoff.json"
    try:
        script = read_project_bytes(args.script).decode().splitlines() if args.script else None
    except (OSError, UnicodeError) as exc:
        raise Refused(f"Cannot read script: {args.script}", "Pass a readable UTF-8 text file with --script") from exc
    if path.name == "handoff.json" and path.is_file():
        if len(paths) != 1:
            raise Refused("Expected one handoff", "ve init handoff.json")
        doc = ingest_handoff(path, root, args.preset, args.clean, script)
    else:
        doc = ingest_media(paths, root, args.preset, script)
    data = dict(project=str(root), cuts=len(doc.cuts), sources={k: s.role for k, s in islice(doc.sources.items(), 20)})
    if len(doc.sources) > 20:
        data.update(sources_total=len(doc.sources), truncated=True)
    return success(doc, data, next_step="ve show schema")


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


def check_rev(root: Path, doc: ProjectDoc, args: Namespace) -> None:
    if args.rev is None or args.rev == doc.rev:
        return
    if not args.merge:
        raise Refused("Stale revision", "ve show status")
    if not 0 <= args.rev < doc.rev or not (root / f".ve/history/r{args.rev}.json").is_file():
        raise Conflict(f"Unavailable revision {args.rev}", "ve show status")


def write(
    root: Path,
    doc: ProjectDoc,
    args: Namespace,
    result: Result,
    issues: tuple[Finding, ...] = (),
    snapshot: ProjectDoc | None = None,
) -> dict[str, object]:
    """Commit a result on doc, the current head. `snapshot` is the revision a tool read, when that can be older."""
    alt: str | None = getattr(args, "alt", None)

    attached: dict[str, list[WordTiming]] = {}

    def prepare(o: Op) -> Op:
        if o.name == "index":
            path = (root / o.args[1]).resolve()
            read_index(path)
            o = replace(o, args=(o.args[0], str(path)))
        if o.name == "words":
            path = (root / o.args[1]).resolve()
            attached[o.args[0]] = read_transcript(path)
            o = replace(o, args=(o.args[0], str(path)))
        return replace(o, by=args.by or o.by)

    ops = tuple(map(prepare, result.ops))
    data = result.data.copy()
    merged_from: int | None = None
    if args.rev is not None and args.rev != doc.rev:
        try:
            head = versioned(doc, alt)
            base = versioned(load(root, args.rev), alt)
        except Refused as e:
            raise Conflict(f"Unavailable revision {args.rev}", "ve show status") from e
        check_merge(base, head, ops, result.assets, read_words(head))
        merged_from = args.rev
    else:
        head = versioned(doc, alt)
    if snapshot is not None and snapshot.rev != doc.rev:
        snap_head = versioned(snapshot, alt)
        try:
            if snapshot.rev != args.rev:
                check_merge(snap_head, head, ops, result.assets, read_words(head))
            if snap_head.sections != head.sections:
                raise Conflict("Changed sections", "ve show sections")
            if any(o.name in LANES["audio"] for o in ops) and (
                snap_head.tracks.audio_fx,
                snap_head.tracks.music,
                snap_head.tracks.sfx,
            ) != (head.tracks.audio_fx, head.tracks.music, head.tracks.sfx):
                raise Conflict("Changed audio tracks", "ve show tracks")
        except Conflict as e:
            raise Conflict(f"Project changed while the tool ran: {e}", shlex.join(["ve", *sys.argv[1:]])) from e
        if merged_from is None:
            merged_from = snapshot.rev
    if merged_from is not None:
        data["merged_from"] = merged_from
    if any(o.name in ("merge", "promote") for o in ops):
        if args.scope:
            raise Refused("Out of scope: branch operation", "ve do --help")
        if alt or len(ops) != 1:
            raise Refused("Use a standalone branch operation on main", BRANCH_FIX)
        updated, changes = integrate(doc, ops[0], read_words(doc))
    else:
        flow_edit = any(o.name in ("keep", "skip", "edge", "drop", "move", "pace", "air", "mute", "audio-fx", "remove") for o in ops)
        transcript = {**read_words(head), **attached} if flow_edit or any(o.name == "accept" for o in ops) else None
        updated, changes, ops = apply_batch(
            head,
            ops,
            alt + ":" if alt else "",
            words=transcript,
        )
        if flow_edit and changes and transcript is not None:
            receipt = flow_receipt(compile_timeline(head, transcript), compile_timeline(updated, transcript), transcript)
            if receipt:
                data["flow"] = receipt[:20]
    if args.scope:
        words = read_words(head)
        check_scope(args.scope, ops, compile_timeline(head, words), compile_timeline(updated, words), words, result.assets)
    existing = {c.id for c in head.cuts} | items(head).keys() | {b.id for b in head.beats}
    created = [key for key in [*(c.id for c in updated.cuts), *items(updated), *(b.id for b in updated.beats)] if key not in existing]
    data["created"] = created[:100]
    if len(created) > 100:
        data["created_total"] = len(created)
    if alt and not changes:
        updated = doc
    elif alt:
        # Branches replay without transcripts. Store each acceptance at its original edges.
        fingerprints = {(a.code, a.at): a.fingerprint for a in updated.accepted}
        ops = tuple(replace(o, id=fingerprints[o.args[0], o.args[1]]) if o.name == "accept" else o for o in ops)
        updated = replace(
            doc,
            rev=updated.rev,
            parent_rev=None,
            state=updated.state,
            versions={**doc.versions, alt: VersionPatch(doc.versions[alt].ops + ops)},
        )
    asset_count = sum(doc.assets.get(k) != v for k, v in result.assets.items())
    if asset_count:
        updated = replace(
            updated, assets={**doc.assets, **result.assets}, state=transition(doc.state, "edit"), rev=doc.rev + 1, parent_rev=None
        )
    data.update(changes=changes[:100], changes_total=len(changes))
    new_pins: frozenset[str] = frozenset(created) if any(o.name in ("music", "sfx", "place") for o in ops) else frozenset()
    response = preview(doc, updated, data, args, issues, new_pins=new_pins)
    if updated != doc and not args.dry:
        counts = Counter(changes)
        if asset_count:
            counts["assets"] = asset_count
        summary = tuple(name if n == 1 else f"{name} ×{n}" for name, n in counts.most_common(16))
        kind = "run" if args.verb == "run" else "merge" if ops[0].name == "merge" else "promote" if ops[0].name == "promote" else "do"
        save(
            root,
            updated,
            CommitInfo(
                kind,
                now_utc(),
                by=args.by,
                msg=args.msg,
                alt=alt,
                tool=getattr(args, "name", ""),
                ops=summary,
                merged_from=merged_from,
            ),
        )
    return response


def preview(
    doc: ProjectDoc,
    updated: ProjectDoc,
    data: dict[str, object],
    args: Namespace,
    extra: tuple[Finding, ...] = (),
    *,
    new_pins: frozenset[str] = frozenset(),
    compiled: CompiledTimeline | None = None,
) -> dict[str, object]:
    data["dry"] = args.dry
    if args.dry:
        data["would_rev"] = updated.rev
    result = success(updated, data, getattr(args, "alt", None), extra, new_pins=new_pins, compiled=compiled)
    if args.dry:
        result.update(rev=doc.rev, state=doc.state)
    return result


def find_tool(root: Path, name: str, trust: bool, issues: list[Finding] | None = None) -> ToolSpec:
    tool = discover(root, trust, issues).get(name)
    if not tool:
        raise Refused("Unknown tool", "ve tools")
    return tool


def tool_catalog(root: Path, args: Namespace) -> dict[str, object]:
    issues: list[Finding] = []
    tools = discover(root, args.trust_project_tools, issues)
    query = (args.search or "").casefold().split()

    def matches(tool: ToolSpec) -> bool:
        fields = [tool.name, tool.summary, tool.kind, *tool.params, *(p.help for p in tool.params.values())]
        text = " ".join(fields).casefold()
        return all(word in text for word in query)

    found = [t for t in tools.values() if not query or matches(t)]
    end = args.offset + 100
    data = dict(
        tools=[
            dict(
                name=t.name,
                summary=t.summary,
                params=t.params,
                kind=t.kind,
                api_version=t.api_version,
                effects="unknown" if t.effects is None else list(t.effects),
            )
            for t in found[args.offset:end]
        ],
        total=len(found),
        truncated=len(found) > end,
    )
    prefix = ["ve", *_project_flag(root, args)]
    trust = ["--trust-project-tools"] if args.trust_project_tools else []
    if len(found) > end:
        search = [f"--search={args.search}"] if query else []
        step = shlex.join([*prefix, "tools", *search, "--offset", str(end), *trust])
    elif len(found) - args.offset == 1:
        step = shlex.join([*prefix, "run", found[-1].name, "--help", *trust])
    elif not found and query:
        step = shlex.join([*prefix, "show", "schema"])
    elif args.offset >= len(found):
        step = shlex.join([*prefix, "tools", *trust])
    else:
        step = shlex.join([*prefix, "run", "--help"])
    if not (root / "ve.json").exists():
        return dict(ok=True, rev=0, state="empty", data=data, findings=issues[:5], findings_total=len(issues), next=step)
    return success(load(root), data, extra=tuple(issues), next_step=step)


def help_context(argv: list[str]) -> tuple[Path, str | None]:
    """Recover project and tool name when argparse stops at --help."""
    parser = argparse.ArgumentParser(add_help=False, exit_on_error=False)
    parser.add_argument("-C", "--project", type=Path, default=Path.cwd())
    # The rest are known only so that the tool name is found wherever it stands.
    for flag in ("--trust-project-tools", "--dry", "--merge"):
        parser.add_argument(flag, action="store_true")
    parser.add_argument("-h", "--help", action="store_true")
    for flags in (("-m", "--msg"), ("--by",), ("--scope",), ("--rev",), ("--alt",)):
        parser.add_argument(*flags)
    parser.add_argument("words", nargs="*")
    try:
        args, _ = parser.parse_known_intermixed_args(argv)
    except argparse.ArgumentError:
        return Path.cwd(), None
    root: Path = args.project.resolve()
    if len(args.words) < 2 or args.words[0] != "run":
        return root, None
    # Plugins may print while they load. Stdout carries only the JSON response.
    with contextlib.redirect_stdout(sys.stderr):
        tool = find_tool(root, args.words[1], args.trust_project_tools)
    usage = [f"{key}=VALUE" if spec.required else f"[{key}=VALUE]" for key, spec in tool.params.items()]
    effects = "unknown" if tool.effects is None else ", ".join(tool.effects) or "none (read-only)"
    lines = [" ".join(["usage: ve run", tool.name, *usage]), "", tool.summary, "", f"kind: {tool.kind}", f"effects: {effects}", ""]
    if tool.params:
        width = max(map(len, tool.params)) + len("=VALUE")
        lines.append("parameters:")
        for key, spec in tool.params.items():
            lines.append(f"  {key + '=VALUE':<{width}}  {spec.help}{' (required)' if spec.required else ''}")
    else:
        lines.append("parameters: none")
    lines += ["", "Options shared by all tools, such as --dry, --alt and --scope: ve run --help", ""]
    return root, "\n".join(lines)


def _project_flag(root: Path, args: Namespace) -> list[str]:
    caller_cwd = getattr(args, "_caller_cwd", None)
    if args.trust_project_tools or (caller_cwd is not None and root != caller_cwd):
        return ["-C", str(root)]
    return []


def tool_params(tool: ToolSpec, args: Namespace, root: Path) -> dict[str, str]:
    head = ["-C", str(root)] if args.trust_project_tools else []
    fix = shlex.join(["ve", *head, "run", tool.name, "--help", *(["--trust-project-tools"] if args.trust_project_tools else [])])
    valid = f"Valid parameters: {', '.join(tool.params)}" if tool.params else f"{tool.name} takes no parameters"
    params: dict[str, str] = {}
    for pair in args.params:
        key, sep, value = pair.partition("=")
        if not sep or not value or key not in tool.params or key in params:
            raise Refused(f"Invalid parameter {pair}, expected key=value. {valid}", fix)
        params[key] = value
    for key, spec in tool.params.items():
        if spec.required and key not in params:
            raise Refused(f"Missing required parameter {key}", fix)
    return params


def check_effects(tool: ToolSpec, result: Result) -> None:
    if tool.kind == "check" and (result.ops or result.assets):
        raise Refused("Checks cannot mutate projects", "ve tools")
    if tool.effects is None:
        return
    promotes = any(o.name == "promote" for o in result.ops)
    produced = dict(
        assets=bool(result.assets) or promotes,
        index=promotes or any(o.name == "index" for o in result.ops),
        timeline=any(o.name != "index" for o in result.ops),
        artifacts=bool(result.artifacts),
    )
    if undeclared := [effect for effect, present in produced.items() if present and effect not in tool.effects]:
        raise Refused(f"{tool.name} returned undeclared effects: {', '.join(undeclared)}", "ve tools")


def _preserve_run_flags(fix: str, tool_name: str, args: Namespace, root: Path) -> str:
    prefix = f"ve run {tool_name} "
    if not fix.startswith((prefix, "ve do ")):
        return fix
    try:
        tokens = shlex.split(fix)
    except ValueError:
        return fix
    extra: list[str] = []
    if args.alt and "--alt" not in tokens:
        extra += ["--alt", args.alt]
    if args.dry and "--dry" not in tokens:
        extra.append("--dry")
    if args.by and "--by" not in tokens:
        extra += ["--by", args.by]
    if args.rev is not None and "--rev" not in tokens:
        extra += ["--rev", str(args.rev)]
    if args.merge and "--merge" not in tokens:
        extra.append("--merge")
    if args.scope and "--scope" not in tokens:
        for scope in args.scope:
            extra += ["--scope", scope]
    if tokens[1] == "run" and args.trust_project_tools and "--trust-project-tools" not in tokens:
        extra.append("--trust-project-tools")
    head_flags = _project_flag(root, args) if "-C" not in tokens and "--project" not in tokens else []
    return shlex.join(["ve", *head_flags, *tokens[1:], *extra])


def run_tool(root: Path, args: Namespace) -> dict[str, object]:
    head_header(root)  # Report a missing project before anything about the tool.
    issues: list[Finding] = []
    tool = find_tool(root, args.name, args.trust_project_tools, issues)
    params = tool_params(tool, args, root)
    # A tool can run for an hour, so edits must not wait for it. Two runs of the same tool still take turns,
    # because they may write the same files. Always take this before the edit lock.
    # Indexing tools extract privacy-gated frames to disk, so keep the edit lock across their run.
    with locked(root, f"run-{tool.name}.lock"):
        if tool.effects and "index" in tool.effects:
            with locked(root):
                doc = load(root)
                check_rev(root, doc, args)
                try:
                    return _run_tool(root, doc, args, tool, params, issues, hold_lock=True)
                except Refused as exc:
                    preserved = _preserve_run_flags(exc.fix, tool.name, args, root)
                    if preserved != exc.fix:
                        raise type(exc)(str(exc), preserved) from exc
                    raise
        with locked(root):
            doc = load(root)
            check_rev(root, doc, args)
        try:
            return _run_tool(root, doc, args, tool, params, issues)
        except Refused as exc:
            preserved = _preserve_run_flags(exc.fix, tool.name, args, root)
            if preserved != exc.fix:
                raise type(exc)(str(exc), preserved) from exc
            raise


def _run_tool(
    root: Path,
    doc: ProjectDoc,
    args: Namespace,
    tool: ToolSpec,
    params: dict[str, str],
    issues: list[Finding],
    *,
    hold_lock: bool = False,
) -> dict[str, object]:

    def cache_dir() -> Path:
        folder = root / ".ve/cache" / tool.name
        folder.mkdir(parents=True, exist_ok=True)
        return folder

    current = versioned(doc, args.alt)
    words = cache(lambda: read_words(current))
    compiled = compile_timeline(current, words())
    services = ToolServices(
        words,
        cache(lambda: visible_indexes(compiled, read_indexes(current))),
        cache(lambda: planned_audio(compiled)),
        cache(lambda: analyze_joins(compiled, words())),
        cache(lambda: current.sections),
        cache(lambda: current.beats),
        cache(cache_dir),
    )
    result = tool.run(ToolCtx(root, args.dry, current, compiled, services), params)
    if not isinstance(result, Result):
        return preview(doc, doc, dict(result=result, created=[]), args, tuple(issues), compiled=compiled)
    check_effects(tool, result)
    issues.extend(result.findings)
    data = result.data.copy()
    if result.artifacts or tool.kind in ("check", "analyzer"):
        data["artifacts"] = result.artifacts
    if tool.kind in ("check", "analyzer") and not (result.ops or result.assets):
        return preview(doc, doc, data, args, tuple(issues), compiled=compiled)
    ops = tuple(replace(parse_op(shlex.join([o.name, *o.args])), by=o.by) for o in result.ops)
    result = Result(data, ops, result.assets)
    if args.dry or not (ops or result.assets):
        return write(root, doc, args, result, tuple(issues))
    if hold_lock:
        return write(root, doc, args, result, tuple(issues))
    with locked(root):
        head = load(root)
        check_rev(root, head, args)
        return write(root, head, args, result, tuple(issues), snapshot=doc)


def dispatch(args: Namespace) -> dict[str, object]:
    args._caller_cwd = Path.cwd().resolve()
    root = args.project.resolve()
    with contextlib.ExitStack() as stack:
        # Renders and their final check exclude each other. Always take this before the edit lock.
        if args.verb == "render" or (args.verb == "check" and args.final):
            stack.enter_context(locked(root, "render.lock"))
        editing = stack.enter_context(contextlib.ExitStack())
        # `ve run` takes the edit lock itself, only to load and to commit.
        if args.verb in ("init", "do", "undo", "render", "export", "check"):
            editing.enter_context(locked(root))
        # Init inputs are caller-relative. Stored layer paths are project-relative.
        if args.verb != "init" and root.is_dir():
            stack.enter_context(contextlib.chdir(root))
        return execute(args, root, editing.close)


def _inputs_unchanged(record: dict[str, object], t: CompiledTimeline) -> bool:
    """The same revision can read replaced media. Receipts from before the inputs field cannot tell."""
    if "inputs" not in record:
        return True
    from .render import input_stamps

    stored = record["inputs"]
    current = input_stamps(t)
    # JSON stores each stamp as a list.
    return isinstance(stored, dict) and stored == {name: stamp and list(stamp) for name, stamp in current.items()}


def _measure_render(path: Path, streams: list[Stream], t: CompiledTimeline) -> tuple[float, float]:
    """Loudness and peak of a render whose streams and frames match the timeline."""
    invalid = HardCheck("Invalid rendered streams or frames", "ve render --final")
    canvas = t.doc.canvas
    video = next((v for v in streams if v.codec_type == "video"), None)
    if video is None or (video.width, video.height) != (canvas.width, canvas.height) or not any(v.codec_type == "audio" for v in streams):
        raise invalid
    try:
        rate = Fraction(video.r_frame_rate)
    except (ValueError, ZeroDivisionError) as e:
        raise invalid from e
    if rate != Fraction(canvas.fps_num, canvas.fps_den):
        raise invalid

    def frames() -> None:
        try:
            found = grid(path, video)
        except (media.ToolFailed, Refused) as e:
            raise invalid from e
        if found != (t.frames, False):
            raise invalid

    def levels() -> tuple[float, float]:
        try:
            return media.loudness(path)
        except IndexError as e:
            raise HardCheck("Silent render", "ve listen at 0s") from e

    # Both read the whole file. The first error in this order wins, whichever finishes first.
    jobs: tuple[Callable[[], tuple[float, float] | None], ...] = (frames, levels)
    measured = media.parallel(lambda job: job(), jobs)[1]
    assert measured is not None
    return measured


def _select_comment(root: Path, args: Namespace, cid: str) -> Comment:
    c = find_comment(comments.load_book(root), cid, deleted=args.verb == "show")
    if args.alt_explicit and args.alt != c.alt:
        raise Refused(f"{cid} belongs to {c.alt or 'main'}", f"ve show comments {cid}")
    args.alt = c.alt
    return c


def _comments(root: Path, args: Namespace) -> dict[str, object]:
    alt = snap = t = words = None
    data: dict[str, object]
    target = args.target or "open"
    cid = None if target in ("open", "resolved", "all") else target
    if args.verb == "show" and cid:
        _select_comment(root, args, cid)
    if args.verb == "show" or args.mode == "add":
        alt = args.alt
        snap, t, words = comment_snapshot(root, alt, args.rev, offline=args.verb == "show")
    doc = snap.doc if snap else load(root)
    if args.verb == "show":
        data = comments.list_comments(
            root,
            t,
            words,
            "all" if cid else target,
            alt,
            args.rev,
            cid,
            20 if args.limit is None else args.limit,
            all_alts=not args.alt_explicit and cid is None,
        )
    else:
        if args.mode == "add":
            assert snap is not None and t is not None and words is not None
            x = y = None
            try:
                if args.xy is not None:
                    x, y = map(float, args.xy.split(","))
            except ValueError as e:
                raise Refused("Invalid coordinates", "Use --xy 0.62,0.31") from e
            from . import inspect

            book, c = comments.create_comment(root, t, words, snap.fp, inspect.frame(t, args.target), args.text, args.by, alt, x, y)
        elif args.mode == "reply":
            book, c = comments.mutate_reply(root, args.target, args.text, args.by, args.if_version)
        elif args.mode == "resolve":
            book, c = comments.mutate_resolve(root, args.target, args.by, args.text, args.if_version)
        else:
            book, c = comments.mutate_reopen(root, args.target, args.if_version)
        data = dict(generation=book.generation, comment=comments.response_comment(c, t, words))
    return dict(ok=True, rev=doc.rev, state=doc.state, data=data, findings=[], findings_total=0, next="ve show comments")


class StaleRender(HardCheck):
    def __init__(self, reason: str, alt: str | None):
        super().__init__("Stale or missing render", "ve render --final" + (f" --alt {shlex.quote(alt)}" if alt else ""))
        self.reason = reason


def _checked_output(receipt: Path, rev: int, alt: str | None, t: CompiledTimeline) -> tuple[Path, tuple[int, ...]]:
    try:
        # Both reads hold the locks and must reject replacement pipes without blocking.
        record = msgspec.json.decode(read_project_bytes(receipt), type=dict[str, object])
        name = record.get("path")
        if not isinstance(name, str) or not name:
            raise ValueError
        path = Path(name)
    except (OSError, ValueError) as exc:
        raise StaleRender("Invalid render receipt", alt) from exc
    try:
        stamp = file_stamp(path)
    except (OSError, ValueError) as exc:
        raise StaleRender("Render file missing or unreadable", alt) from exc
    if record.get("proxy"):
        raise HardCheck("Proxy render cannot pass final check", "ve render --final")
    if record.get("rev") != rev or record.get("alt") != alt:
        raise StaleRender("Render belongs to a different revision or version", alt)
    if (
        not path.is_file()
        or (record.get("size"), record.get("mtime_ns")) != stamp[:2]
        or ("output" in record and record["output"] != list(saved_stamp(stamp)))
    ):
        raise StaleRender("Render file changed or was replaced", alt)
    if not _inputs_unchanged(record, t):
        raise StaleRender("Source media changed or is missing", alt)
    return path, stamp


def execute(args: Namespace, root: Path, unlock: Callable[[], object]) -> dict[str, object]:
    verb = args.verb
    if verb == "init":
        return initialize(args)
    if verb == "tools":
        return tool_catalog(root, args)
    if verb == "show" and args.mode == "schema" and not (root / "ve.json").exists() and not args.alt and not args.span:
        doc = ProjectDoc()
        data = show(compile_timeline(doc, {}), args, {}, root)
        return dict(ok=True, rev=0, state="empty", data=data, findings=[], findings_total=0, next="ve init --help")
    if verb == "comment" or (verb == "show" and args.mode == "comments"):
        return _comments(root, args)
    if verb == "log":
        head = head_header(root)
        page = history(root, args.limit, args.before, args.by, args.alt, head=head)
        return dict(ok=True, rev=page["head_rev"], state=head.state, data=page, findings=[], findings_total=0, next="ve show status")
    if verb == "run":
        return run_tool(root, args)
    doc = load(root)
    if verb == "do":
        check_rev(root, doc, args)
        return edit(root, doc, args)
    if verb == "undo":
        if args.by:
            ops = [Op("remove", (key,)) for key, o in items(doc).items() if o.by == args.by]
            if not ops:
                raise Refused(f"No track ops by {args.by}", "ve show tracks")
            updated, _ = apply_ops(doc, ops)
            response = success(updated, dict(by=args.by, removed=len(ops)))
            save(root, updated, CommitInfo("undo_by", now_utc(), removed_by=args.by, msg=args.msg or f"undo ops by {args.by}"))
            return response
        restored, commit = prepare_undo(root, doc, args.to, args.msg)
        response = success(restored, dict(undone=doc.rev))
        save(root, restored, commit)
        return response
    if verb == "cache":
        cache = Cache(root)
        data: dict[str, object] = dict(cache.status())
        if args.mode == "gc":
            import shutil

            budget = max(0, int(args.max_gb * 1e9))
            removed = cache.evict_lru(budget)
            removed.extend(play_cache.prune(root, keep_keys={play_cache.render_key(doc, root=root)}, max_groups=8, max_bytes=budget))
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
    comment = None
    if verb == "look" and args.mode == "at" and ID.fullmatch(args.target or ""):
        comment = _select_comment(root, args, args.target)
    current = versioned(doc, args.alt)
    words = read_words(current)
    t = compile_timeline(current, words)
    if verb == "review" or (verb == "show" and args.mode in ("digest", "index")):
        if args.mode == "index":
            data = show(t, args, words, root)
        else:
            notes = [c for c in comments.load_book(root).items if c.alt == args.alt and c.status == "open"]
            indexes = read_indexes(current)
            if args.mode == "section":
                data = review_section(t, args.name, words, indexes, notes, full=args.full, limit=args.limit or 5)
                if args.pack:
                    if not re.fullmatch(r"[\w-]+", args.name):
                        raise Refused("Invalid section name", "ve show sections")
                    folder = root / ".ve/review" / args.name
                    atomic(folder / "packet.json", data)
                    rows = cast(list[dict[str, object]], data["sources"])
                    paths = dict.fromkeys(track["path"] for row in rows for track in cast(list[dict[str, str]], row["tracks"]))
                    (folder / "sources.txt").write_text("".join(f"{path}\n" for path in paths))
                    data["pack"] = str(folder)
            else:
                data = digest(t, words, indexes, notes, limit=args.limit or 20)
        return dict(ok=True, rev=doc.rev, state=doc.state, data=data, findings=[], findings_total=0, next="ve show sections")
    if verb == "show":
        if args.mode == "findings":
            t = replace(t, findings=(*t.findings, *camera_findings(t, root)))
        data = show(t, args, words, root)
        extra = comments.count_findings(None) if args.mode == "status" and data["comments_open"] is None else ()
        if args.mode == "joins":
            extra = tuple(msgspec.convert(data["sound_jumps"], type=list[Finding]))
        next_step = data.get("next")
        return success(doc, data, args.alt, extra, compiled=t, next_step=next_step if isinstance(next_step, str) else None)
    if verb == "look" and args.mode == "compare":
        return success(doc, compare_view(root, doc, args, root / ".ve/inspect"), args.alt)
    if verb in ("look", "listen"):
        return success(doc, inspect_view(t, args, root / ".ve/inspect", comment), args.alt)
    if any(f.sev == "hard" for f in t.findings):
        raise HardCheck("Hard findings", "ve show findings")
    if verb == "check":
        if missing_files(t, root):
            raise HardCheck("Missing media", "ve show findings")
        data = dict(final=args.final, render_verified=False)
        jumps: dict[str, Finding] = {}
        if args.audio:
            from . import audio_analysis

            records, jumps = audio_analysis.analyze(t, words, root, True)
            data.update(audio_analyzed=True, sound_jumps=len(jumps), analyzed_joins=len(records))
        receipt = root / ".ve/last_render.json"
        if args.final and receipt.exists():
            path, stamp = _checked_output(receipt, doc.rev, args.alt, t)
            try:
                streams = probe(path).streams
            except (OSError, media.ToolFailed) as exc:
                raise HardCheck("Unreadable render", "ve render --final") from exc

            def check_again() -> None:
                try:
                    if _checked_output(receipt, doc.rev, args.alt, t) == (path, stamp):
                        return
                except StaleRender:
                    pass
                raise HardCheck("Stale or missing render", "ve render --final")

            try:
                lufs, peak = _measure_render(path, streams, t)
            except (HardCheck, media.ToolFailed, OSError, TimeoutExpired):
                # A replacement during the scan takes precedence over a scan error.
                check_again()
                raise
            check_again()
            if lufs <= -70 or peak > 0:
                raise HardCheck("Silent or clipping render", "ve listen at 0s")
            data.update(render_verified=True, frames=t.frames, lufs=lufs, peak_dbfs=peak)
        return success(doc, data, args.alt, (*jumps.values(), *camera_findings(t, root)), compiled=t)
    start = end = None
    if verb == "render" and args.span is not None:
        if not args.proxy:
            raise Refused("--span requires --proxy", "ve render --proxy --span k1-k5")
        start, end = span_frames(t, args.span)
        end = min(t.frames, end)
    otio = verb == "export" and args.mode == "otio"
    out: Path = (
        root / args.out
        if args.out
        else root / ("timeline.otio" if otio else "proxy.mp4" if verb == "render" and args.proxy else "render.mp4")
    )
    if verb == "render" and args.span is not None and not args.out:
        slug = re.sub(r"[^\w.-]+", "-", args.span).strip("-") or "span"
        out = root / f"proxy-{slug}.mp4"
    if out.suffix.lower() != (".otio" if otio else ".mp4"):
        raise Refused("Unexpected output extension", "ve render --help")
    result: dict[str, object] = dict(path=str(out))
    if otio:
        atomic(out, to_otio(t, t.findings))
    else:
        from .render import input_stamps, keep_sources, render

        # Encode the loaded snapshot without blocking edits. Publish it only if every file it read is unchanged.
        keep_sources(t, out)
        inputs = input_stamps(t)
        unlock()
        tmp = out.with_name(f"{uuid4()}{out.suffix}")
        failure: Exception | None = None
        try:
            try:
                render(
                    t,
                    tmp,
                    getattr(args, "proxy", False),
                    getattr(args, "codec", "h264"),
                    getattr(args, "backend", "auto"),
                    start=start,
                    end=end,
                    project_dir=root,
                    on_chunks=lambda counts: result.update(chunks=counts),
                    inputs=inputs,
                )
            except Exception as e:
                # A half-written input can surface as an encoder failure.
                failure = e
            if input_stamps(t) != inputs:
                raise Refused("An input changed while rendering", shlex.join(["ve", *sys.argv[1:]])) from failure
            if failure:
                raise failure
            # Rename changes ctime. Keep the pre-rename identity to catch a concurrent replacement.
            before = file_stamp(tmp)
            tmp.replace(out)
            output = file_stamp(out)
            if output[:4] != before[:4]:
                raise Refused("Output changed while publishing", "ve render --final")
        finally:
            tmp.unlink(missing_ok=True)
        if start is not None and end is not None:
            result.update(span=[start, end], duration_s=(end - start) / t.fps)
        elif verb == "render":
            atomic(
                root / ".ve/last_render.json",
                dict(
                    rev=doc.rev,
                    path=str(out.resolve()),
                    alt=args.alt,
                    proxy=args.proxy,
                    size=output[0],
                    mtime_ns=output[1],
                    output=saved_stamp(output),
                    # What the render read, checked before it was published. Edits may have changed a file since.
                    inputs=inputs,
                ),
            )
    step = None
    if verb == "render" and not args.proxy:
        project = ["-C", str(root)] if root != args._caller_cwd else []
        version = ["--alt", args.alt] if args.alt else []
        step = shlex.join(["ve", *project, "check", "--final", *version])
    return success(doc, result, args.alt, compiled=t, next_step=step)


def _terminate(signum: int, _frame: object) -> None:
    # Let media.run unwind and terminate its isolated process group.
    raise SystemExit(128 + signum)


def main() -> int:
    if threading.current_thread() is not threading.main_thread():
        return _main()
    signals = [signal.SIGTERM]
    if hasattr(signal, "SIGHUP") and signal.getsignal(signal.SIGHUP) != signal.SIG_IGN:
        signals.append(signal.SIGHUP)
    previous = {sig: signal.signal(sig, _terminate) for sig in signals}
    try:
        return _main()
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)
        media.kill_all()


def _main() -> int:
    code = 0
    try:
        try:
            args = parse()
        except Help as e:
            root, text = help_context(sys.argv[1:])
            rev, state, step = 0, "empty", "ve init --help"
            if (root / "ve.json").exists():
                try:
                    head = head_header(root)
                    rev, state, step = head.rev, head.state, "ve show schema"
                except (OSError, Refused):
                    state, step = "unknown", "ve show status"
            return_help = dict(ok=True, rev=rev, state=state, data=dict(help=text or str(e)), findings=[], findings_total=0, next=step)
            print(msgspec.json.encode(return_help).decode())
            return 0
        if args.verb == "play":
            from .play import serve

            serve(args.project.resolve(), args.port, args.alt)
            return 0
        with contextlib.redirect_stdout(sys.stderr):
            result = dispatch(args)
        payload = msgspec.json.encode(result)
    except Refused as e:
        code = 4 if isinstance(e, HardCheck) else 3 if isinstance(e, BackendUnavailable) else 2
        payload = msgspec.json.encode(
            dict(
                ok=False,
                code="CONFLICT" if isinstance(e, Conflict) else {2: "REFUSED", 3: "MISSING_MEDIA_OR_BACKEND", 4: "HARD_CHECK"}[code],
                error=str(e),
                fix=e.fix,
                **({"reason": e.reason} if isinstance(e, StaleRender) else {}),
            )
        )
    except Exception as e:
        code = 1
        payload = msgspec.json.encode(dict(ok=False, code="INTERNAL", error=f"{type(e).__name__}: {e}", fix="Report bug or inspect stderr"))
    print(payload.decode())
    return code


if __name__ == "__main__":
    sys.exit(main())
