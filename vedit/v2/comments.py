"""Review sidecar. Project history and review history have independent locks."""

import fcntl
from collections.abc import Callable
from functools import lru_cache
from pathlib import Path

import msgspec
from msgspec.structs import replace

from .core import comments as core
from .core.comments import Change, Comment, CommentBook, Words
from .core.schema import Finding, Refused
from .core.timeline import CompiledTimeline
from .snapshot import comment_snapshot
from .store import atomic, now_utc, read_project_bytes


def load_book(root: Path) -> CommentBook:
    try:
        book = msgspec.json.decode(read_project_bytes(root / ".ve/comments.json"), type=CommentBook)
    except FileNotFoundError:
        return CommentBook()
    except (OSError, Refused) as e:
        raise Refused("Cannot read comments.json", "Restore .ve/comments.json from backup") from e
    except msgspec.DecodeError as e:
        raise Refused("Corrupt comments.json", "Restore .ve/comments.json from backup") from e
    if book.v != 1:
        raise Refused("Unsupported comments version", "Use a compatible ve version")
    if book.next_id != len(book.items) + 1 or any(c.id != f"n{i}" for i, c in enumerate(book.items, 1)):
        raise Refused("Invalid comment IDs", "Restore .ve/comments.json from backup")
    return book


@lru_cache(maxsize=32)
def _generation(root: Path, inode: int, mtime: int) -> int:
    return load_book(root).generation


def book_generation(root: Path) -> int:
    try:
        stat = (root / ".ve/comments.json").stat()
        return _generation(root, stat.st_ino, stat.st_mtime_ns)
    except (OSError, Refused):
        return 0


def open_count(root: Path) -> int | None:
    try:
        return sum(c.status == "open" for c in load_book(root).items)
    except (Refused, OSError):
        return None


def count_findings(count: int | None) -> tuple[Finding, ...]:
    if count is not None:
        return ()
    return (
        Finding(
            "CORRUPT_COMMENTS", "advisory", ".ve/comments.json", "Cannot read comments", "Check .ve/comments.json or restore it from backup"
        ),
    )


def response_comment(c: Comment, timeline: CompiledTimeline | None, words: Words | None = None) -> dict[str, object]:
    """Keep long review histories on disk and return the latest replies in chronological order."""
    data = core.project_comment(replace(c, replies=c.replies[-20:]), timeline, words)
    if len(c.replies) > 20:
        data.update(replies_total=len(c.replies), replies_truncated=True)
    return data


def list_comments(
    root: Path,
    timeline: CompiledTimeline | None,
    words: Words | None,
    status: str = "open",
    alt: str | None = None,
    rev: int | None = None,
    cid: str | None = None,
    limit: int = 20,
    *,
    all_alts: bool = False,
) -> dict[str, object]:
    if status not in ("open", "resolved", "all"):
        raise Refused("Invalid status", "Use open, resolved or all")
    book = load_book(root)
    rows = [c for c in book.items if c.status != "deleted" and (all_alts or c.alt == alt) and (rev is None or c.rev == rev)]
    selected = (
        [core.find_comment(book, cid, deleted=True)] if cid is not None else [c for c in rows if status == "all" or c.status == status]
    )
    limit = max(0, min(limit, 500))
    projections = {alt: (timeline, words)}
    window = selected[-limit:] if limit else []
    for c in window:
        if not all_alts and c.alt != alt:
            raise Refused(f"{c.id} belongs to {c.alt or 'main'}", f"ve show comments {c.id}")
        if c.alt not in projections:
            try:
                _, branch, transcript = comment_snapshot(root, c.alt, rev, offline=True)
                projections[c.alt] = branch, transcript
            except Refused:
                # The branch may have been removed since the review.
                projections[c.alt] = None, None
    return dict(
        generation=book.generation,
        comments=[response_comment(c, *projections[c.alt]) for c in window],
        open_count=sum(c.status == "open" for c in rows),
        resolved_count=sum(c.status == "resolved" for c in rows),
        total=len(selected),
        truncated=len(selected) > limit,
    )


def _write(root: Path, change: Callable[[CommentBook], Change]) -> Change:
    folder = root / ".ve"
    folder.mkdir(exist_ok=True)
    with (folder / "comments.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        book, c = change(load_book(root))
        atomic(folder / "comments.json", book)
        return book, c


def create_comment(
    root: Path,
    timeline: CompiledTimeline,
    words: Words,
    fp: str,
    frame: int,
    text: str,
    by: str,
    alt: str | None = None,
    x: float | None = None,
    y: float | None = None,
) -> Change:
    return _write(root, lambda b: core.add_comment(b, timeline, words, fp, frame, text, by, now_utc(), alt, x, y))


def mutate_reply(root: Path, cid: str, text: str, by: str, expected_version: int | None = None) -> Change:
    return _write(root, lambda b: core.reply_comment(b, cid, text, by, now_utc(), expected_version))


def mutate_resolve(root: Path, cid: str, by: str, resolution: str = "", expected_version: int | None = None) -> Change:
    return _write(root, lambda b: core.resolve_comment(b, cid, by, now_utc(), resolution, expected_version))


def mutate_reopen(root: Path, cid: str, expected_version: int | None = None) -> Change:
    return _write(root, lambda b: core.reopen_comment(b, cid, expected_version))


def mutate_delete(root: Path, cid: str, expected_version: int | None = None) -> Change:
    return _write(root, lambda b: core.delete_comment(b, cid, expected_version))


def mutate_restore(root: Path, cid: str, expected_version: int | None = None) -> Change:
    return _write(root, lambda b: core.restore_comment(b, cid, expected_version))
