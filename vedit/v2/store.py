import fcntl
import os
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile

import msgspec
from msgspec.structs import replace

from .core.schema import ProjectDoc, Refused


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


def load(root: Path, rev: int | None = None) -> ProjectDoc:
    path = root / ("ve.json" if rev is None else f".ve/history/r{rev}.json")
    if not path.exists():
        raise Refused(f"No {path}", "ve init --help")
    return msgspec.json.decode(path.read_bytes(), type=ProjectDoc)


def save(root: Path, doc: ProjectDoc) -> None:
    atomic(root / f".ve/history/r{doc.rev}.json", doc)
    atomic(root / "ve.json", doc)


def undo(root: Path, to: int | None = None) -> ProjectDoc:
    current = load(root)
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
    save(root, restored)
    return restored


@contextmanager
def locked(root: Path) -> Generator[None, None, None]:
    path = root / ".ve/lock"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        yield
