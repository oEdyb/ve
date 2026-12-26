import fcntl
import os
import re
import stat
from collections.abc import Generator
from contextlib import contextmanager
from datetime import UTC, datetime
from io import BufferedReader
from pathlib import Path
from tempfile import NamedTemporaryFile

import msgspec
from msgspec.structs import replace

from .core.diff import diff_docs
from .core.schema import CommitInfo, ProjectDoc, ProjectState, Refused


def atomic(path: Path, data: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
        try:
            f.write(msgspec.json.encode(data))
            f.flush()
            os.fsync(f.fileno())
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)


@contextmanager
def _project_file(path: Path) -> Generator[BufferedReader, None, None]:
    # A restore can replace a regular file with a pipe between scanning and opening.
    with open(path, "rb", opener=lambda name, flags: os.open(name, flags | os.O_NONBLOCK)) as file:
        if not stat.S_ISREG(os.stat(file.fileno()).st_mode):
            raise Refused(f"Expected a regular file: {path}", "Restore the project JSON file")
        yield file


def read_project_bytes(path: Path) -> bytes:
    with _project_file(path) as file:
        return file.read()


def load(root: Path, rev: int | None = None) -> ProjectDoc:
    path = root / ("ve.json" if rev is None else f".ve/history/r{rev}.json")
    if not path.exists():
        raise Refused(f"No {path}", "ve init --help")
    return decode_project(read_project_bytes(path), path, rev)


def decode_project(raw: bytes, path: Path, rev: int | None) -> ProjectDoc:
    try:
        doc = msgspec.json.decode(raw, type=ProjectDoc)
    except msgspec.DecodeError as exc:
        raise Refused(f"Invalid {path.name}", "Restore a verified copy from .ve/history/ or a backup") from exc
    if rev is not None and doc.rev != rev:
        raise Refused(f"History revision mismatch for r{rev}", "Restore the original history file")
    return doc


def now_utc() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def save(root: Path, doc: ProjectDoc, commit: CommitInfo) -> ProjectDoc:
    doc = replace(doc, commit=commit)
    path = root / f".ve/history/r{doc.rev}.json"
    head_rev = head_header(root).rev if (root / "ve.json").exists() else 0
    # History is written first. Only the published head makes it immutable.
    if doc.rev <= head_rev and path.exists():
        if read_project_bytes(path) != msgspec.json.encode(doc):
            raise Refused(f"History r{doc.rev} already exists", "Restore ve.json from .ve/history/ or use a fresh project directory")
    else:
        atomic(path, doc)
    atomic(root / "ve.json", doc)
    return doc


class _Header(msgspec.Struct):
    rev: int
    parent_rev: int | None = None
    state: ProjectState = "empty"
    commit: CommitInfo | None = None


def head_header(root: Path) -> _Header:
    path = root / "ve.json"
    if not path.exists():
        raise Refused(f"No {path}", "ve init --help")
    try:
        return msgspec.json.decode(read_project_bytes(path), type=_Header)
    except msgspec.DecodeError as exc:
        raise Refused(f"Invalid {path.name}", "Restore a verified copy from .ve/history/ or a backup") from exc


class _HistoryChanged(Exception):
    """The scanned identities cannot be used for this page."""


class HistoryCache:
    """Last stage page plus stamps for validated headers beyond it."""

    def __init__(self) -> None:
        self.entries: dict[tuple[int, ...], dict[str, object] | None] = {}


def _stamp(rev: int, s: os.stat_result) -> tuple[int, ...]:
    return rev, s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns


def _directory_stamp(folder: Path) -> tuple[int, ...] | None:
    try:
        s = folder.stat()
    except OSError:
        return None
    return s.st_dev, s.st_ino, s.st_mtime_ns, s.st_ctime_ns


def _history_files(folder: Path, head_rev: int, collect_stamps: bool) -> tuple[list[int], dict[int, tuple[int, ...]]]:
    stamps: dict[int, tuple[int, ...]] = {}
    revs: list[int] = []
    for path in folder.glob("r*.json"):
        match = re.fullmatch(r"r([1-9][0-9]*)\.json", path.name)
        if not match or (rev := int(match[1])) > head_rev:
            continue
        if collect_stamps:
            try:
                s = path.stat()
            except OSError:
                if path.is_file():  # Preserve is_file's handling of broken links and permission errors.
                    revs.append(rev)
                continue
            if not stat.S_ISREG(s.st_mode):
                continue
            stamps[rev] = _stamp(rev, s)
        elif not path.is_file():
            continue
        revs.append(rev)
    revs.sort(reverse=True)
    return revs, stamps


def history(
    root: Path,
    limit: int = 20,
    before: int | None = None,
    by: str | None = None,
    alt: str | None = None,
    *,
    cache: HistoryCache | None = None,
    head: _Header | None = None,
) -> dict[str, object]:
    folder = root / ".ve/history"
    if by is not None or alt is not None:
        cache = None  # Filtered totals depend on each commit's metadata.
    directory = _directory_stamp(folder) if cache else None
    if directory is None:
        cache = None
    head = head or head_header(root)
    limit = max(1, min(200, limit))
    saved = cache.entries if cache else {}
    fresh: dict[tuple[int, ...], dict[str, object] | None] = {}
    revs, stamps = _history_files(folder, head.rev, cache is not None)

    def read(rev: int) -> bytes:
        with _project_file(folder / f"r{rev}.json") as file:
            data = file.read()
            # A restore can swap directories between the scan and open. Never publish
            # comparisons under another file's identity, even if the old path returns.
            if cache:
                try:
                    actual = _stamp(rev, os.fstat(file.fileno()))
                except OSError as exc:
                    raise _HistoryChanged from exc
                if actual != stamps.get(rev):
                    raise _HistoryChanged
            return data

    entries: list[dict[str, object]] = []
    total = 0
    # Reuse the predecessor on contiguous pages. A filtered gap still needs the actual chronological parent.
    previous: ProjectDoc | None = None
    for i, rev in enumerate(revs):
        if before is not None and rev >= before:
            continue
        parent = revs[i + 1] if i + 1 < len(revs) else None
        # A visible comparison depends on both files. A header beyond the page depends only on itself.
        key = stamps.get(rev, ())
        if key and total < limit:
            predecessor = stamps.get(parent) if parent is not None else (0,)
            key = key + predecessor if predecessor else ()
        if key in saved:
            hit = fresh[key] = saved[key]
            if hit is not None:
                entries.append(hit)
            total += 1
            continue
        entry: dict[str, object] = dict(rev=rev, parent_rev=parent)
        try:
            cached = previous if previous and previous.rev == rev else None
            raw = b"" if cached else read(rev)
            header = cached or msgspec.json.decode(raw, type=_Header)
            if header.rev != rev:
                raise ValueError
            info = header.commit
            if by is not None and (not info or info.by != by):
                continue
            if alt is not None and (info.alt if info and info.alt else "main") != alt:
                continue
            if total < limit:
                entry["state"] = header.state
                if info:
                    entry.update(msgspec.to_builtins(info))
                else:
                    entry["kind"] = "legacy"
                current = cached or msgspec.json.decode(raw, type=ProjectDoc)
                previous = msgspec.json.decode(read(parent), type=ProjectDoc) if parent else None
                if previous and previous.rev != parent:
                    previous = None
                    raise ValueError
                entry["changes"] = diff_docs(previous, current, info.alt if info else None)
            if key:
                fresh[key] = entry if total < limit else None
        except _HistoryChanged:
            # Earlier hits may already belong to the old directory. Start over
            # without a cache, so even repeated restores cannot trigger a loop.
            return history(root, limit, before, by, alt)
        except (OSError, ValueError, KeyError, IndexError):
            entry.update(error=f"Cannot compare history r{rev}", fix="ve show status")
        total += 1
        if total <= limit:
            entries.append(entry)
    if cache:
        # Cache hits and vanished files never reach fstat. A restore during
        # the scan can even give us valid stamps from two different directories.
        if _directory_stamp(folder) != directory:
            return history(root, limit, before, by, alt)
        # Replace as a unit so concurrent requests keep their own snapshot.
        cache.entries = fresh
    truncated = total > limit
    return dict(entries=entries, head_rev=head.rev, total=total, truncated=truncated, next_before=entries[-1]["rev"] if truncated else None)


def undo(root: Path, to: int | None = None, msg: str = "", by: str = "") -> ProjectDoc:
    restored, commit = prepare_undo(root, load(root), to, msg, by)
    return save(root, restored, commit)


def prepare_undo(root: Path, current: ProjectDoc, to: int | None, msg: str, by: str = "") -> tuple[ProjectDoc, CommitInfo]:
    target = (current.rev - 1 if current.parent_rev is None else current.parent_rev) if to is None else to
    if target < 1 or target >= current.rev:
        raise Refused("Expected earlier revision", "ve show status")
    doc = load(root, target)
    counters = {k: max(v, doc.counters.get(k, 1)) for k, v in current.counters.items()}
    prev_parent = doc.rev - 1 if doc.parent_rev is None else doc.parent_rev
    restored = replace(
        doc,
        rev=current.rev + 1,
        parent_rev=prev_parent,
        next_id=max(doc.next_id, current.next_id),
        counters={**doc.counters, **counters},
    )
    return restored, CommitInfo("undo", now_utc(), by=by, msg=msg or f"undo to r{target}", restores=target)


@contextmanager
def locked(root: Path, name: str = "lock") -> Generator[None, None, None]:
    path = root / ".ve" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        yield
