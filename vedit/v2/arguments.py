import argparse
import shlex
from pathlib import Path
from typing import Any, Never

from .core.schema import PRESETS, Refused, clean_msg, valid_agent


class Help(Exception):
    pass


class Parser(argparse.ArgumentParser):
    def error(self, message: str) -> Never:
        raise Refused(message, f"{self.prog} --help")

    def parse_known_args(self, *args: Any, **kwargs: Any) -> tuple[Any, list[str]]:
        # A subcommand normally hands its unknown options up to the top-level parser, which would point at the wrong help.
        known, unknown = super().parse_known_args(*args, **kwargs)
        # argparse stops collecting nargs="*" at the first option after the tool name.
        if self.prog == "ve run" and unknown and all("=" in x and not x.startswith("-") for x in unknown):
            known.params.extend(unknown)
            unknown = []
        if unknown:
            self.error(f"unrecognized arguments: {' '.join(unknown)}")
        return known, unknown

    def print_help(self, file: object = None) -> None:
        raise Help(self.format_help())


def _check_target(args: argparse.Namespace) -> None:
    """Refuse a target the show mode would ignore, so nobody reads the full listing as a filtered one."""
    mode: str = args.mode
    if args.target is None or mode in ("at", "comments", "joins", "unused"):
        return
    value = shlex.quote(args.target)
    fix = {
        "sections": f"ve review section {value}",
        "digest": f"ve review section {value}",
        "words": f"ve show words --search {value}",
        "index": f"ve show index --search {value}",
        "cuts": f"ve show cuts --span {value}",
        "tracks": f"ve show tracks --span {value}",
    }.get(mode, f"ve show {mode}")
    raise Refused(f"ve show {mode} takes no target, got {args.target}", fix)


def build_parser() -> Parser:
    parser = Parser(
        prog="ve",
        description="Start with ve init. Discover edits with ve show schema and plugins with ve tools. "
        "Render with ve render --final, then ve check --final.",
    )
    verbs = parser.add_subparsers(dest="verb", required=True)
    init = verbs.add_parser("init", help="Import takes or pair screen + webcam with --preset split")
    init.add_argument(
        "sources",
        nargs="+",
        help="Media files, handoff.json, or role=PATH pairs (screen=, camera=, mic=, system=, dialogue=). "
        "In --preset split, two unlabeled files pair as screen + camera.",
    )
    init.add_argument("--preset", choices=list(PRESETS), default="short")
    parser.add_argument("-C", "--project", type=Path, default=Path.cwd())
    init.add_argument("--script", type=Path)
    init.add_argument("--clean", action="store_true")
    show = verbs.add_parser("show", help="Inspect cuts, tracks, words, comments, joins and unused footage")
    show.add_argument(
        "mode",
        nargs="?",
        default="status",
        choices=[
            "sections",
            "beats",
            "digest",
            "index",
            "joins",
            "unused",
            "comments",
            "map",
            "status",
            "words",
            "cuts",
            "tracks",
            "findings",
            "at",
            "schema",
        ],
    )
    review = verbs.add_parser("review", help="Summarize the edit or package a section with --full --pack")
    review.add_argument("mode", nargs="?", choices=["section"])
    review.add_argument("name", nargs="?")
    review.add_argument("--full", action="store_true")
    review.add_argument("--pack", action="store_true")
    review.add_argument("--limit", type=int)
    show.description = "Use ve show cuts for timing and ve show tracks for transitions, layouts, audio effects and other edits."
    show.add_argument("--unused", action="store_true")
    show.add_argument("--kind")
    show.add_argument("--source")
    show.add_argument("target", nargs="?")
    show.add_argument("--min", help="Minimum unused gap duration (default 2s)")
    show.add_argument("--search", help="Find a phrase in kept words or unused footage")
    show.add_argument("--analyze", action="store_true", help="Measure acoustic changes at joins")
    show.add_argument("--full", action="store_true", help="Include complete source records or clean joins")
    show.add_argument("--span")
    show.add_argument("--limit", type=int, help="Maximum rows to return")
    show.add_argument("--rev", type=int)
    pace = show.add_mutually_exclusive_group()
    pace.add_argument("--quick", action="store_true", help="Map from cached signals only, without decoding footage")
    pace.add_argument("--wait", action="store_true", help="Map after decoding all footage, however long it takes")
    comment = verbs.add_parser("comment", help="Add, reply to, resolve or reopen a review note")
    modes = comment.add_subparsers(dest="mode", required=True)
    for mode in ("add", "reply", "resolve", "reopen"):
        subcommand = modes.add_parser(mode)
        subcommand.add_argument("target", help="Timeline pin such as f30, 1s or k1" if mode == "add" else "Comment ID such as n1")
        subcommand.add_argument("--by", default="local", help="Reviewer name (default local)")
        subcommand.add_argument("-C", "--project", type=Path, default=argparse.SUPPRESS)
        if mode == "add":
            subcommand.add_argument("--xy", help="Pin x,y from 0 to 1 measured from top left")
            subcommand.add_argument("--alt", help="Timeline branch (default main)")
            subcommand.add_argument("--rev", type=int, help="Pin to this revision (default current)")
        else:
            subcommand.add_argument("--if-version", type=int, help="Reject if the comment version has changed")
        if mode in ("add", "reply"):
            subcommand.add_argument("text", help="Review message")
        if mode == "resolve":
            subcommand.add_argument("text", nargs="?", default="", help="Optional resolution note")
    edit = verbs.add_parser(
        "do",
        help="Apply quoted edits in a batch or preview with --dry",
        description='Batch edits, e.g. ve do "edge k1 end c0@4s" "text 0s Hello dur=1s". '
        "keep appends a cut. Use edge to trim one. Run promote and merge separately.",
    )
    edit.add_argument("ops", nargs="*", help="Quoted operations, one per argument (see ve show schema)")
    log = verbs.add_parser("log", help="Inspect revision history by author or version")
    log.add_argument("--limit", type=int, default=20, help="Entries per page (1–200, default 20)")
    log.add_argument("--before", type=int, help="Only revisions older than N")
    log.add_argument("--by", help="Filter by author")
    log.add_argument("--alt", help="Filter by branch, including main")
    revert = verbs.add_parser("undo", help="Restore a revision or remove one author's track edits")
    undo = revert.add_mutually_exclusive_group()
    undo.add_argument("--to", type=int)
    undo.add_argument("--by")
    tools = verbs.add_parser("tools", help="Find plugins by name or purpose with --search")
    tools.add_argument("--search", help="Match text in plugin names, summaries, kinds and parameters")
    tools.add_argument("--offset", type=int, default=0, help="Skip this many matches (100 tools per page)")
    run = verbs.add_parser("run", help="Run a plugin. See ve run NAME --help for parameters")
    run.add_argument("name", help="Find plugins with ve tools. Inspect one with ve run NAME --help")
    run.add_argument("params", nargs="*", help="Pass each parameter as key=value")
    for p in (edit, run, revert):
        p.add_argument("-m", "--msg", default="")
    for p in (tools, run):
        p.add_argument("--trust-project-tools", action="store_true")
    for p in (run, edit):
        p.add_argument("--dry", action="store_true")
        p.add_argument("--by")
        p.add_argument("--scope", action="append", default=[])
        p.add_argument("--rev", type=int)
        p.add_argument("--merge", action="store_true")
    look = verbs.add_parser("look", help="Inspect frames, source footage or compare versions")
    look.add_argument("mode", choices=["source", "storyboard", "join", "at", "strip", "span", "clip", "wave", "compare"])
    listen = verbs.add_parser("listen", help="Hear joins, audition repairs or solo a source track")
    listen.add_argument("mode", choices=["join", "joins", "at"])
    listen.add_argument("--variants", action="store_true")
    listen.add_argument("--track", choices=["microphone", "system"], help="Solo edited source audio before ducking, music and SFX (at only)")
    look.add_argument("target", nargs="?")
    look.add_argument("other", nargs="?")
    look.add_argument("--at", help="Comma-separated timestamps, frames or pins to compare")
    look.add_argument("--span", help="Timeline span to compare, e.g. 0s-30s or k1-k5")
    look.add_argument("--count", type=int, help="Number of sampled timestamp pairs (1–12, default 6)")
    listen.add_argument("target", nargs="?", help="joins accepts jN or N, omit for all joins. at takes a timeline span")
    check = verbs.add_parser("check", help="Verify the timeline, audio or final render")
    check.add_argument("--final", action="store_true")
    check.add_argument("--audio", action="store_true")
    play = verbs.add_parser("play", help="Open the live editor and review player")
    play.add_argument("--port", type=int, default=0)
    render = verbs.add_parser("render", help="Render a proxy, a preview span or a final video")
    group = render.add_mutually_exclusive_group()
    group.add_argument("--proxy", action="store_true")
    group.add_argument("--final", action="store_true")
    render.add_argument("--span", help="Proxy range, e.g. k1-k5, k2 or 0s-60s")
    render.add_argument("--codec", choices=["h264", "hevc", "av1"], default="h264")
    render.add_argument("--backend", choices=["auto", "ffmpeg", "klippt"], default="auto")
    export = verbs.add_parser("export", help="Export an OpenTimelineIO timeline")
    export.add_argument("mode", choices=["otio"])
    for p in (render, export):
        p.add_argument("--out", type=Path)
    for p in (edit, run, review, show, look, listen, play, render, export, check):
        p.add_argument("--alt")
    cache = verbs.add_parser("cache", help="Inspect, verify or prune cached media")
    cache.add_argument("mode", nargs="?", default="status", choices=["status", "gc", "verify"])
    cache.add_argument("--max-gb", type=float, default=10)
    for sub in verbs.choices.values():
        sub.add_argument("-C", "--project", type=Path, default=argparse.SUPPRESS)
    return parser


def parse() -> argparse.Namespace:
    args = build_parser().parse_args()
    args.alt_explicit = getattr(args, "alt", None) is not None
    if args.alt_explicit and args.alt == "main" and args.verb != "log":
        args.alt = None
    if getattr(args, "by", None) is not None:
        args.by = valid_agent(args.by)
    if hasattr(args, "msg"):
        args.msg = clean_msg(args.msg)
    if args.verb == "review" and (args.mode or args.pack) and not args.name:
        raise Refused("Expected section name", "ve review section NAME")
    if args.verb in ("review", "show") and args.mode in ("index", "section", "digest", None) and args.limit is not None and args.limit < 1:
        raise Refused("Expected positive limit", f"ve {args.verb} --help")
    if args.verb == "show":
        _check_target(args)
        if (args.quick or args.wait) and args.mode != "map":
            flag = "--quick" if args.quick else "--wait"
            raise Refused(f"{flag} requires map", f"ve show map {flag}")
        if (args.unused or args.kind or args.source) and args.mode != "index":
            raise Refused("Expected index mode", "ve show index")
        if args.analyze and args.mode != "joins":
            raise Refused("--analyze requires joins", "ve show joins --analyze")
        if args.full and args.mode not in ("status", "joins"):
            raise Refused("--full requires status or joins", "ve show status --full")
        if args.mode != "unused" and args.min is not None:
            raise Refused("--min requires unused", "ve show unused --help")
        if args.mode not in ("unused", "words", "index") and args.search is not None:
            raise Refused("--search requires words or unused", "ve show words --search TEXT")
        if args.mode == "unused" and args.span is not None:
            raise Refused("Use a source range instead of --span", "ve show unused c0@1s-3s")
        if args.rev is not None and args.mode != "comments":
            raise Refused("--rev is only supported with ve show comments", "ve show comments --rev N")
        if args.span is not None and args.mode == "comments":
            raise Refused("--span is unsupported with ve show comments", "ve show comments --help")
    if args.verb == "tools" and args.offset < 0:
        raise Refused("Expected nonnegative offset", "ve tools --help")
    if args.verb == "listen" and args.track and args.mode != "at":
        raise Refused("--track requires listen at", f"ve listen at 0s-1s --track {args.track}")
    if args.verb == "look":
        if args.mode != "compare" and (args.other is not None or args.at is not None or args.span is not None or args.count is not None):
            raise Refused("Option is only supported with ve look compare", "ve look compare --help")
        if args.mode == "compare":
            if not args.target:
                raise Refused("Expected at least one compare target", "ve look compare main alt")
            if args.alt_explicit and args.other is not None:
                raise Refused("Pass explicit targets without --alt", "ve look compare A B")
            if args.at is not None and args.span is not None:
                raise Refused("Use either --at or --span with ve look compare", "ve look compare --help")
            if args.at is not None and args.count is not None:
                raise Refused("Use either --at or --count with ve look compare", "ve look compare --help")
            if args.count is not None and not 1 <= args.count <= 12:
                raise Refused("Expected --count 1..12", "ve look compare --help")
    if args.verb in ("run", "do"):
        args.by = args.by or ""
        if args.merge and args.rev is None:
            raise Refused("--merge requires --rev", "ve show status")
    if args.verb == "log" and (args.limit is None or not 1 <= args.limit <= 200):
        raise Refused("Expected limit 1..200", "ve log --help")
    return args
