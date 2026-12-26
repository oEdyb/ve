import errno
import fcntl
import os
import sqlite3
import time
from collections.abc import Callable, Generator
from contextlib import contextmanager, suppress
from os import stat_result
from pathlib import Path
from stat import S_ISREG

from vedit import media


def file_stamp(path: Path) -> tuple[int, ...]:
    """A replacement or rewrite can preserve both size and modification time."""
    stat = path.stat()
    return stat.st_size, stat.st_mtime_ns, stat.st_dev, stat.st_ino, stat.st_ctime_ns


def saved_stamp(stamp: tuple[int, ...]) -> tuple[int, ...]:
    """Drop st_dev before saving to disk; filesystems such as Btrfs change device numbers on reboot."""
    return stamp[0], stamp[1], stamp[3], stamp[4]


def persistent_stamp(path: Path) -> tuple[int, ...]:
    """File identity for saved receipts and caches across reboots."""
    return saved_stamp(file_stamp(path))


def _artifact_kind(kind: str, stat: stat_result) -> str:
    # Preserve the shared SQLite schema. Hardlinking a chunk for muxing changes ctime on every reuse.
    # Omit st_dev, which changes across reboots on filesystems such as Btrfs.
    if kind == "chunk":
        return f"chunk:{stat.st_ino}:{stat.st_mtime_ns}"
    if kind == "cfr":
        return f"cfr:{stat.st_ino}:{stat.st_mtime_ns}:{stat.st_ctime_ns}"
    return kind


def _matches(path: Path, size: int, kind: str, *, require_stamp: bool = True) -> bool:
    # One stat: a concurrent gc may remove the file at any moment.
    try:
        stat = path.stat(follow_symlinks=False)
    except FileNotFoundError:
        return False
    if not S_ISREG(stat.st_mode) or stat.st_size != size:
        return False
    family, sep, _ = kind.partition(":")
    if family not in ("chunk", "cfr"):
        return True
    if not sep and not require_stamp:
        return True
    return kind == _artifact_kind(family, stat)


class Cache:
    def __init__(self, project_dir: Path, global_dir: Path | None = None):
        self.root = global_dir or project_dir / ".ve/cache"
        self.root.mkdir(parents=True, exist_ok=True)
        # The folder this cache opened, through any symlinked project or global root. Eviction removes only inside it.
        found = self.root.stat()
        self._root_id = found.st_dev, found.st_ino
        self._root_real = self.root.resolve()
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
                where, size, mtime, ino, ctime = media.saved_identity(path)
            except OSError:
                return None
            # A reboot can renumber st_dev, so the dev column holds the resolved path instead.
            # Older ve stores integers there and never matches these rows.
            return where, ino, size, mtime, ctime, rate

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
            stat = path.stat(follow_symlinks=False)
            self.db.execute(
                "INSERT OR REPLACE INTO artifacts VALUES(?,?,?,?,?,?)",
                (key, _artifact_kind(kind, stat), str(path.absolute()), stat.st_size, time.time_ns(), pinned),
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
        row = self.db.execute("SELECT size_bytes,kind FROM artifacts WHERE key=? AND path=?", (key, str(path.absolute()))).fetchone()
        return row is not None and _matches(path, row[0], row[1])

    def _evict(self, key: str, path: Path) -> bool:
        # A symlink loop can raise RuntimeError during resolution. Keep unreadable entries visible to verify.
        try:
            if not path.resolve(strict=path.is_symlink()).is_relative_to(self.root.resolve()):
                return False
            self._unlink_inside(path)
        except (OSError, RuntimeError):
            return False
        self.db.execute("DELETE FROM artifacts WHERE key=?", (key,))
        return True

    def _pinned_root(self, folder: Path, flags: int = 0) -> int:
        fd = os.open(folder, os.O_RDONLY | os.O_DIRECTORY | flags)
        try:
            found = os.fstat(fd)
        except BaseException:
            os.close(fd)
            raise
        if (found.st_dev, found.st_ino) == self._root_id:
            return fd
        os.close(fd)
        raise OSError(errno.ESTALE, "Not this cache's folder", str(folder))

    def _open_root(self, path: Path) -> tuple[int, Path]:
        """Open this cache's root where a stored entry path names it, by the identity recorded at open.

        The root's own spelling and its resolved path may pass through symlinked project or global folders.
        Either one that no longer opens the root fails closed, with no further search. A project or global
        root opened under another alias stored paths under that spelling. Search those top-down for a real
        folder that is the root, skipping only symlinks: a link inside the cache back to the root never
        counts, and any other error fails closed. So does a spelling whose last folder, the root itself, is
        a link. Folders below the root are walked without following symlinks.
        """
        for anchor in (self.root.absolute(), self._root_real):
            if path.is_relative_to(anchor):
                return self._pinned_root(anchor), anchor
        for folder in reversed(path.parents):
            try:
                return self._pinned_root(folder, os.O_NOFOLLOW), folder
            except OSError as error:
                # ESTALE: another real folder, such as one above the root. ELOOP or ENOTDIR: a symlinked alias.
                if error.errno not in (errno.ESTALE, errno.ELOOP, errno.ENOTDIR):
                    raise
        raise OSError(errno.EXDEV, "Cache entry outside the cache", str(path))

    def _unlink_inside(self, path: Path) -> None:
        """Remove a cache entry through descriptors pinned from the cache root.

        A folder swapped for a symlink after the check above must not redirect removal outside the cache.
        """
        if ".." in path.parts:
            raise OSError(errno.EINVAL, "Cache entry is not a file inside the cache", str(path))
        folder, anchor = self._open_root(path)
        try:
            parts = path.relative_to(anchor).parts
            if not parts:
                raise OSError(errno.EINVAL, "Cache entry is not a file inside the cache", str(path))
            for name in parts[:-1]:
                try:
                    inner = os.open(name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=folder)
                except FileNotFoundError:
                    return  # Already gone with its folder, as unlink(missing_ok=True) treated it.
                old, folder = folder, inner
                os.close(old)
            with suppress(FileNotFoundError):
                # Unlinking never follows the final name, so a symlink entry loses only the link.
                os.unlink(parts[-1], dir_fd=folder)
        finally:
            os.close(folder)

    def keep_recent(self, kind: str, count: int) -> None:
        """Remove all but the count most recently used unpinned artifacts whose kind starts with kind."""
        with self.db:
            self.db.execute("BEGIN IMMEDIATE")
            query = "SELECT key,path FROM artifacts WHERE substr(kind,1,?)=? AND pinned=0 ORDER BY last_used_at DESC LIMIT -1 OFFSET ?"
            for k, p in self.db.execute(query, (len(kind), kind, count)).fetchall():
                self._evict(k, Path(p))

    def status(self) -> dict[str, int]:
        count, size = self.db.execute("SELECT count(*),coalesce(sum(size_bytes),0) FROM artifacts").fetchone()
        return dict(count=count, size_bytes=size)

    def verify(self) -> list[str]:
        return [
            k
            for k, p, n, kind in self.db.execute("SELECT key,path,size_bytes,kind FROM artifacts")
            if not _matches(Path(p), n, kind, require_stamp=False)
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
                if self._evict(k, Path(p)):
                    removed.append(k)
                    size -= n
        return removed
