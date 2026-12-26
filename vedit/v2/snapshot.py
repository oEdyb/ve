"""Shared project snapshots for stage media and review commands."""

import hashlib
from pathlib import Path
from typing import NamedTuple
from urllib.parse import urlencode

import msgspec
from msgspec.structs import replace

from . import play_cache
from .core.comments import Words
from .core.ops import versioned
from .core.schema import ProjectDoc, Refused
from .core.timeline import CompiledTimeline, compile_timeline
from .ingest import read_words
from .store import read_project_bytes


def absolute_sources(doc: ProjectDoc, root: Path) -> ProjectDoc:
    def fix(value: str | None) -> str | None:
        return value if value is None or Path(value).is_absolute() else str(root / value)

    sources = {
        k: replace(
            s,
            path=fix(s.path) or s.path,
            normalized_path=fix(s.normalized_path),
            words_path=fix(s.words_path),
            index_path=fix(s.index_path),
        )
        for k, s in doc.sources.items()
    }
    return replace(doc, sources=sources)


class StageError(Refused):
    def __init__(self, code: str, message: str, fix: str, status: int = 409):
        super().__init__(message, fix)
        self.code = code
        self.status = status


class Snapshot(NamedTuple):
    doc: ProjectDoc
    alt: str | None
    fp: str
    key: str
    native_available: bool

    def query(self) -> str:
        return urlencode({"key": self.key, "rev": self.doc.rev, "alt": self.alt or "main"})


def checked_key(value: str) -> str:
    if not play_cache.KEY.fullmatch(value):
        raise StageError("BAD_REQUEST", "Invalid key or fingerprint", "Use 12 lowercase hex digits", 400)
    return value


def load_snapshot(root: Path, alt: str | None, rev: int | None, expected: str | None = None) -> Snapshot:
    path = root / ("ve.json" if rev is None else f".ve/history/r{rev}.json")
    try:
        raw = read_project_bytes(path)
    except FileNotFoundError as e:
        raise StageError("NOT_FOUND", f"Missing {path.name}", "ve log", 404) from e
    fp = hashlib.sha256(raw).hexdigest()[:12]
    if expected is not None and checked_key(expected) != fp:
        raise StageError("STALE_TARGET", "Snapshot has changed", "Refresh /api/state and retry")
    doc = msgspec.json.decode(raw, type=ProjectDoc)
    if rev is not None and doc.rev != rev:
        raise Refused(f"History revision mismatch for r{rev}", "Restore the original history file")
    return Snapshot(doc, alt, fp, *play_cache.render_identity(doc, alt, root))


def comment_snapshot(
    root: Path, alt: str | None, rev: int | None, fp: str | None = None, *, offline: bool = False
) -> tuple[Snapshot, CompiledTimeline | None, Words | None]:
    snap = load_snapshot(root, alt, rev)
    if fp is not None and fp != snap.fp:
        raise StageError("STALE_TARGET", "Snapshot has changed", "Refresh /api/state and retry")
    doc = absolute_sources(versioned(snap.doc, alt), root)
    try:
        if any(not Path(s.media).is_file() for s in doc.sources.values()):
            raise FileNotFoundError
        words = read_words(doc)
        return snap, compile_timeline(doc, words), words
    except (OSError, msgspec.DecodeError, Refused) as e:
        if offline:
            return snap, None, None
        raise Refused("Unavailable comment snapshot", "Restore source media and transcripts") from e
