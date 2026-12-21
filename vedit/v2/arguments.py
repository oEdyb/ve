import argparse
import re
from pathlib import Path
from typing import Never

from .core.schema import PRESETS, Refused


class Help(Exception):
    pass


class Parser(argparse.ArgumentParser):
    def error(self, message: str) -> Never:
        raise Refused(message, "ve --help")

    def print_help(self, file: object = None) -> None:
        raise Help(self.format_help())


def agent(value: str) -> str:
    if not re.fullmatch(r"[\w.-]+", value):
        raise Refused("Invalid agent", "ve --help")
    return value


def parse() -> argparse.Namespace:
    parser = Parser(prog="ve")
    verbs = parser.add_subparsers(dest="verb", required=True)
    init = verbs.add_parser("init")
    init.add_argument("sources", nargs="+", type=Path)
    init.add_argument("--preset", choices=list(PRESETS), default="short")
    parser.add_argument("-C", "--project", type=Path, default=Path.cwd())
    init.add_argument("--script", type=Path)
    init.add_argument("--clean", action="store_true")
    show = verbs.add_parser("show")
    show.add_argument("mode", nargs="?", default="status", choices=["map", "status", "words", "cuts", "tracks", "findings", "at", "schema"])
    show.add_argument("target", nargs="?")
    show.add_argument("--span")
    show.add_argument("--limit", type=int, default=100)
    edit = verbs.add_parser("do")
    edit.add_argument("ops", nargs="*")
    undo = verbs.add_parser("undo").add_mutually_exclusive_group()
    undo.add_argument("--to", type=int)
    undo.add_argument("--by", type=agent)
    tools = verbs.add_parser("tools")
    run = verbs.add_parser("run")
    run.add_argument("name")
    run.add_argument("params", nargs="*")
    for p in (tools, run):
        p.add_argument("--trust-project-tools", action="store_true")
    for p in (run, edit):
        p.add_argument("--dry", action="store_true")
        p.add_argument("--by", type=agent)
        p.add_argument("--scope", action="append", default=[])
        p.add_argument("--rev", type=int)
        p.add_argument("--merge", action="store_true")
    look = verbs.add_parser("look")
    look.add_argument("mode", choices=["storyboard", "join", "at", "strip", "span", "clip", "wave"])
    listen = verbs.add_parser("listen")
    listen.add_argument("mode", choices=["joins", "at"])
    for p in (look, listen):
        p.add_argument("target", nargs="?")
    check = verbs.add_parser("check")
    check.add_argument("--final", action="store_true")
    play = verbs.add_parser("play")
    play.add_argument("--port", type=int, default=0)
    render = verbs.add_parser("render")
    group = render.add_mutually_exclusive_group()
    group.add_argument("--proxy", action="store_true")
    group.add_argument("--final", action="store_true")
    render.add_argument("--codec", choices=["h264", "hevc", "av1"], default="h264")
    render.add_argument("--backend", choices=["auto", "ffmpeg", "klippt"], default="auto")
    export = verbs.add_parser("export")
    export.add_argument("mode", choices=["otio"])
    for p in (render, export):
        p.add_argument("--out", type=Path)
    for p in (edit, show, look, listen, play, render, export, check):
        p.add_argument("--alt")
    cache = verbs.add_parser("cache")
    cache.add_argument("mode", choices=["status", "gc", "verify"])
    cache.add_argument("--max-gb", type=float, default=10)
    for sub in verbs.choices.values():
        sub.add_argument("-C", "--project", type=Path, default=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.verb in ("run", "do"):
        args.by = args.by or ""
        if args.merge and args.rev is None:
            raise Refused("--merge requires --rev", "ve show status")
    return args
