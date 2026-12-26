import fcntl
import sqlite3
import time
from collections.abc import Callable, Generator
from contextlib import contextmanager, suppress
from pathlib import Path
from stat import S_ISREG

from vedit import media


def file_stamp(path: Path) -> tuple[int, ...]:
    """A replacement or rewrite can preserve both size and modification time."""
    stat = path.stat()
    return stat.st_size, stat.st_mtime_ns, stat.st_dev, stat.st_ino, stat.st_ctime_ns


class Cache:
    def __init__(self, project_dir: Path, global_dir: Path | None = None):
        self.root = global_dir or project_dir / ".ve/cache"
        self.root.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(self.root / "index.sqlite", timeout=30)
        try:
            self.db.executescript("""
    CREATE TABLE IF NOT EXISTS fingerprints(dev,ino,size,mtime_ns,ctime_ns,sha,PRIMARY KEY(dev,ino,size,mtime_ns,ctime_ns));
    CREATE TABLE IF NOT EXISTS artifacts(key TEXT PRIMARY KEY,kind,path TEXT UNIQUE,size_bytes,last_used_at,pinned);
    CREATE TABLE IF NOT EXISTS grids(dev,ino,size,mtime_ns,ctime_ns,rate,ticks,PRIMARY KEY(dev,ino,size,mtime_ns,ctime_ns,rate));
    """)
        except BaseException:
            self.db.close()
            raise

    def file_fingerprint(self, path: Path) -> str:
        def identity() -> tuple[int, ...]:
            s = path.stat()
            return s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns

        for _ in range(2):
            key = identity()
            row = self.db.execute("SELECT sha FROM fingerprints WHERE (dev,ino,size,mtime_ns,ctime_ns)=(?,?,?,?,?)", key).fetchone()
            sha = str(row[0]) if row else media.sha256(path)
            if identity() == key:
                if row:
                    return sha
                break
        else:
            raise OSError(f"File changed while hashing {path}")
        with self.db:
            self.db.execute("INSERT OR REPLACE INTO fingerprints VALUES(?,?,?,?,?,?)", (*key, sha))
        return sha

    def frame_grid(self, path: Path, rate: str, measure: Callable[[], int]) -> int:
        """Remember what measure() says about this file at this frame rate until the file changes."""

        def identity() -> tuple[object, ...] | None:
            try:
                s = path.stat()
            except OSError:
                return None
            return s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns, rate

        key = identity()
        if key is None:
            return 0
        row = self.db.execute("SELECT ticks FROM grids WHERE (dev,ino,size,mtime_ns,ctime_ns,rate)=(?,?,?,?,?,?)", key).fetchone()
        if row:
            return int(row[0])
        ticks = measure()
        if identity() != key:
            return 0
        with self.db:
            self.db.execute("INSERT OR REPLACE INTO grids VALUES(?,?,?,?,?,?,?)", (*key, ticks))
        return ticks

    def register(self, key: str, kind: str, path: Path, pinned: bool = False) -> None:
        with self.db:
            self.db.execute("BEGIN IMMEDIATE")
            pinned = pinned or bool(
                self.db.execute("SELECT 1 FROM artifacts WHERE (key=? OR path=?) AND pinned=1", (key, str(path.absolute()))).fetchone()
            )
            self.db.execute(
                "INSERT OR REPLACE INTO artifacts VALUES(?,?,?,?,?,?)",
                (key, kind, str(path.absolute()), path.stat().st_size, time.time_ns(), pinned),
            )

    def touch(self, keys: list[str]) -> None:
        """Mark reused artifacts as recent in one commit, the last key as the newest. One that gc evicted meanwhile stays evicted."""
        if not keys:
            return
        now = time.time_ns()
        with self.db:
            self.db.execute("BEGIN IMMEDIATE")
            self.db.executemany("UPDATE artifacts SET last_used_at=? WHERE key=?", [(now + i, key) for i, key in enumerate(keys)])

    @contextmanager
    def claim(self, key: str, wait: float) -> Generator[bool]:
        """Lock the stripe of an artifact key, so two processes rarely make the same artifact at once.

        Yields False when another process still holds it after wait seconds. A dead process holds nothing.
        Without working locks it yields True unlocked, as if no other process ran. Keys sharing a stripe only wait for each other.
        """
        try:
            folder = self.root / "locks"
            folder.mkdir(exist_ok=True)
            handle = (folder / f"{key[-2:]}.lock").open("a")
        except OSError:
            yield True
            return
        with handle:
            deadline = time.monotonic() + wait
            while True:
                try:
                    fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    claimed = True
                except BlockingIOError:
                    claimed = False
                except OSError:
                    claimed = True  # No working locks here.
                if claimed or time.monotonic() >= deadline:
                    break
                time.sleep(0.05)
            yield claimed

    def chunk(self, key: str) -> Path:
        return self.root / "chunks" / f"{key}.mp4"

    def soundtrack(self, key: str) -> Path:
        return self.root / "audio" / f"{key}.m4a"

    def reusable(self, key: str, path: Path) -> bool:
        row = self.db.execute("SELECT size_bytes FROM artifacts WHERE key=? AND path=?", (key, str(path.absolute()))).fetchone()
        try:
            # One stat: a concurrent gc may remove the file at any moment.
            stat = path.stat()
        except FileNotFoundError:
            return False
        return row is not None and S_ISREG(stat.st_mode) and stat.st_size == row[0]

    def keep_recent(self, kind: str, count: int) -> None:
        """Remove all but the count most recently used unpinned artifacts whose kind starts with kind."""
        with self.db:
            self.db.execute("BEGIN IMMEDIATE")
            query = "SELECT key,path FROM artifacts WHERE substr(kind,1,?)=? AND pinned=0 ORDER BY last_used_at DESC LIMIT -1 OFFSET ?"
            for k, p in self.db.execute(query, (len(kind), kind, count)).fetchall():
                path = Path(p)
                # A symlink loop can raise RuntimeError during resolution. Leave unreadable entries for gc.
                with suppress(OSError, RuntimeError):
                    if path.resolve(strict=path.is_symlink()).is_relative_to(self.root.resolve()):
                        path.unlink(missing_ok=True)
                        self.db.execute("DELETE FROM artifacts WHERE key=?", (k,))

    def status(self) -> dict[str, int]:
        count, size = self.db.execute("SELECT count(*),coalesce(sum(size_bytes),0) FROM artifacts").fetchone()
        return dict(count=count, size_bytes=size)

    def verify(self) -> list[str]:
        return [
            k
            for k, p, n in self.db.execute("SELECT key,path,size_bytes FROM artifacts")
            if not Path(p).is_file() or Path(p).stat().st_size != n
        ]

    def evict_lru(self, max_bytes: int) -> list[str]:
        removed: list[str] = []
        with self.db:
            self.db.execute("BEGIN IMMEDIATE")
            size = self.status()["size_bytes"]
            if size <= max_bytes:
                return removed
            for k, p, n in self.db.execute("SELECT key,path,size_bytes FROM artifacts WHERE pinned=0 ORDER BY last_used_at").fetchall():
                if size <= max_bytes:
                    break
                path = Path(p)
                if not path.resolve().is_relative_to(self.root.resolve()):
                    continue
                path.unlink(missing_ok=True)
                self.db.execute("DELETE FROM artifacts WHERE key=?", (k,))
                removed.append(k)
                size -= n
        return removed
