import errno
import fcntl
import os
import sqlite3
import time
from collections.abc import Callable, Generator
from contextlib import ExitStack, contextmanager, suppress
from os import stat_result
from pathlib import Path
from stat import S_ISREG
from tempfile import TemporaryDirectory
from typing import Literal

from vedit import media
from vedit.v2.core.schema import Refused

_PIN_SUFFIX_LENGTH = 16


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
    if kind in ("chunk", "room"):
        return f"{kind}:{stat.st_ino}:{stat.st_mtime_ns}"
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
    if family not in ("chunk", "room", "cfr"):
        return True
    if not sep and not require_stamp:
        return True
    return kind == _artifact_kind(family, stat)


@contextmanager
def private_work(root: Path | None) -> Generator[Path]:
    """Prefer the project filesystem for hard links, but never stage under the cache."""
    with ExitStack() as stack:
        try:
            work = stack.enter_context(TemporaryDirectory(dir=root, prefix=".ve-render-"))
        except OSError:
            work = stack.enter_context(TemporaryDirectory())
        yield Path(work)


class RedirectedCache(Refused):
    """A cache path changed or points to an unexpected file type."""


class Cache:
    def __init__(self, project_dir: Path, global_dir: Path | None = None):
        self.root = global_dir or project_dir / ".ve/cache"
        self._project_dir = project_dir if self.root.absolute() == (project_dir / ".ve/cache").absolute() else None
        try:
            fd = self._root_fd(create=True)
        except OSError as exc:
            if self._project_dir is None or exc.errno not in (errno.ENOTDIR, errno.ELOOP):
                raise
            raise RedirectedCache("Redirected project cache", "Use real directories for .ve and .ve/cache") from exc
        try:
            found = os.fstat(fd)
            self._root_id = found.st_dev, found.st_ino
            self._root_real = self.root.resolve(strict=True)
            self._index_id: tuple[int, int] | None = None
            self.db = self._connect(fd, create=True)
        finally:
            os.close(fd)
        try:
            self.db.executescript(f"""
    CREATE TABLE IF NOT EXISTS fingerprints(dev,ino,size,mtime_ns,ctime_ns,sha,PRIMARY KEY(dev,ino,size,mtime_ns,ctime_ns));
    CREATE TABLE IF NOT EXISTS artifacts(key TEXT PRIMARY KEY,kind,path TEXT UNIQUE,size_bytes,last_used_at,pinned);
    CREATE INDEX IF NOT EXISTS pinned_artifact_paths ON artifacts(path) WHERE pinned=1;
    CREATE INDEX IF NOT EXISTS pinned_artifact_suffixes ON artifacts(substr(path,-{_PIN_SUFFIX_LENGTH})) WHERE pinned=1;
    CREATE TABLE IF NOT EXISTS grids(dev,ino,size,mtime_ns,ctime_ns,rate,ticks,PRIMARY KEY(dev,ino,size,mtime_ns,ctime_ns,rate));
    """)
        except BaseException:
            self.db.close()
            raise

    def private_work(self):
        return private_work(self._project_dir)

    def _check_index(self, folder: int, *, create: bool = False) -> None:
        # The project alias can still name the original directory after SQLite's resolved parent was replaced.
        if not os.path.samestat(os.fstat(folder), self._root_real.lstat()):
            raise RedirectedCache("Project cache changed", "Try again")
        for name in ("index.sqlite", "index.sqlite-wal", "index.sqlite-shm", "index.sqlite-journal"):
            try:
                info = os.stat(name, dir_fd=folder, follow_symlinks=False)
            except FileNotFoundError as exc:
                if name == "index.sqlite" and not create:
                    raise RedirectedCache("Cache index disappeared", "Render again") from exc
                continue  # SQLite creates the index and can remove a sidecar at any time.
            if not S_ISREG(info.st_mode):
                raise RedirectedCache(f"Unsafe cache file: {name}", "Use regular files for the cache database and its sidecars")

            if name == "index.sqlite":
                # Workers share a database, not just its folder. A regular replacement can
                # belong to another project, even when the directory itself never moved.
                identity = info.st_dev, info.st_ino
                if self._index_id is not None and identity != self._index_id:
                    raise RedirectedCache("Cache index changed", "Render again")
                self._index_id = identity

    def _connect(self, folder: int, *, create: bool = False) -> sqlite3.Connection:
        # sqlite3 accepts a pathname, not a directory descriptor. These checks catch existing redirects
        # and lasting swaps before schema writes, but cannot make SQLite's own file opens atomic.
        self._check_index(folder, create=create)
        index = self._root_real / "index.sqlite"
        if create:
            db = sqlite3.connect(index, timeout=30)
        else:
            # A worker may only reopen an existing database, even if the directory changes during connect.
            try:
                db = sqlite3.connect(f"{index.as_uri()}?mode=rw", uri=True, timeout=30)
            except sqlite3.OperationalError as exc:
                raise RedirectedCache("Cannot reopen the cache index", "Render again") from exc
        try:
            try:
                os.close(self._root_fd())
                self._check_index(folder)
            except OSError as exc:
                raise RedirectedCache("Cache changed while opening its database", "Try again") from exc
            return db
        except BaseException:
            db.close()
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

    def _artifact_paths(self, path: Path) -> tuple[str, str]:
        # Resolve only the cache root. Keep the original spelling for legacy lookups.
        absolute = path.absolute()
        root = self.root.absolute()
        stored = self._root_real / absolute.relative_to(root) if absolute.is_relative_to(root) else absolute
        return str(stored), str(absolute)

    def _legacy_pin(self, stored: Path) -> bool:
        # Old rows may use another project alias. Only resolve possible matches,
        # and never use a resolved legacy path as a deletion target.
        # Hash-based names have a selective suffix independent of the project alias.
        # Short names need the original scan because the index includes part of the folder.
        suffix = "/" + stored.name
        if len(suffix) >= _PIN_SUFFIX_LENGTH:
            rows = self.db.execute(
                f"SELECT path FROM artifacts WHERE pinned=1 AND substr(path,-{_PIN_SUFFIX_LENGTH})=?", (suffix[-_PIN_SUFFIX_LENGTH:],)
            )
        else:
            rows = self.db.execute("SELECT path FROM artifacts INDEXED BY pinned_artifact_paths WHERE pinned=1")
        for (raw,) in rows:
            if raw.endswith(suffix):
                try:
                    if Path(raw).resolve(strict=True) == stored:
                        return True
                except (OSError, RuntimeError):
                    return True  # An unreadable alias may still protect this file.
        return False

    def register(self, key: str, kind: str, path: Path, pinned: bool = False, *, published: stat_result | None = None) -> None:
        with self.db:
            self.db.execute("BEGIN IMMEDIATE")
            stored, legacy = self._artifact_paths(path)
            pinned = (
                pinned
                or bool(
                    self.db.execute("SELECT 1 FROM artifacts WHERE (key=? OR path IN (?,?)) AND pinned=1", (key, stored, legacy)).fetchone()
                )
                or self._legacy_pin(Path(stored))
            )
            stat = path.stat(follow_symlinks=False)
            if published is not None:
                # A concurrent publisher or gc may have replaced our name. Never stamp their bytes with our key.
                if not S_ISREG(stat.st_mode) or not os.path.samestat(stat, published):
                    return
                stat = published
            if legacy != stored:
                self.db.execute("DELETE FROM artifacts WHERE path=?", (legacy,))
            self.db.execute(
                "INSERT OR REPLACE INTO artifacts VALUES(?,?,?,?,?,?)",
                (key, _artifact_kind(kind, stat), stored, stat.st_size, time.time_ns(), pinned),
            )

    def touch(self, keys: list[str]) -> None:
        """Mark reused artifacts as recent in one commit, the last key as the newest. One that gc evicted meanwhile stays evicted."""
        if not keys:
            return
        now = time.time_ns()
        with self.db:
            self.db.execute("BEGIN IMMEDIATE")
            self.db.executemany("UPDATE artifacts SET last_used_at=? WHERE key=?", [(now + i, key) for i, key in enumerate(keys)])

    def _open_stripe(self, name: str, flags: int) -> int:
        # Pin both directories so a swap between mkdir and open cannot redirect the create.
        if "/" in name:
            raise OSError(errno.EINVAL, "Invalid lock name", name)
        with ExitStack() as dirs:
            root, _ = self._open_root(self._root_real)
            dirs.callback(os.close, root)
            with suppress(FileExistsError):
                os.mkdir("locks", dir_fd=root)
            folder = os.open("locks", os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=root)
            dirs.callback(os.close, folder)
            stripe = os.open(name, flags | os.O_NONBLOCK | os.O_NOFOLLOW | os.O_NOCTTY, 0o666, dir_fd=folder)
            # The caller takes ownership only after directory cleanup succeeds.
            try:
                dirs.close()
            except BaseException:
                os.close(stripe)
                raise
            return stripe

    @contextmanager
    def claim(self, key: str, wait: float) -> Generator[bool]:
        """Lock the stripe of an artifact key, so two processes rarely make the same artifact at once.

        Yields False when another process still holds it after wait seconds. A dead process holds nothing.
        Without working locks it yields True unlocked, as if no other process ran. Keys sharing a stripe only wait for each other.
        """
        media.check_cancelled("chunk claim")
        with ExitStack() as stack:
            try:
                handle = stack.enter_context(open(f"{key[-2:]}.lock", "a", opener=self._open_stripe))
                if not S_ISREG(os.fstat(handle.fileno()).st_mode):
                    raise OSError(errno.EINVAL, "Not a regular lock file", handle.name)
            except OSError:
                stack.close()  # In particular, never hold a FIFO writer through the encode.
                media.check_cancelled("chunk claim")
                yield True
                return
            deadline = time.monotonic() + wait
            while True:
                try:
                    fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    claimed = True
                except BlockingIOError:
                    media.check_cancelled("chunk claim")
                    claimed = False
                except OSError:
                    claimed = True  # No working locks here.
                if claimed or time.monotonic() >= deadline:
                    break
                time.sleep(0.05)
                media.check_cancelled("chunk claim")
            media.check_cancelled("chunk claim")
            yield claimed

    def chunk(self, key: str) -> Path:
        return self.root / "chunks" / f"{key}.mp4"

    def soundtrack(self, key: str) -> Path:
        return self.root / "audio" / f"{key}.m4a"

    def artifact(self, key: str, path: Path) -> tuple[int, str] | None:
        return self.db.execute(
            "SELECT size_bytes,kind FROM artifacts WHERE key=? AND path IN (?,?)", (key, *self._artifact_paths(path))
        ).fetchone()

    def reusable(self, key: str, path: Path) -> bool:
        row = self.artifact(key, path)
        return row is not None and _matches(path, row[0], row[1])

    def link_artifact(self, key: str, path: Path, link: Path, directory: int) -> bool:
        """Check the linked file too, since the folder behind the name can change after the first check."""
        try:
            if not self.reusable(key, path):
                return False
        except OSError:
            return False
        try:
            os.link(path.name, link, src_dir_fd=directory, follow_symlinks=False)
        except OSError as exc:
            if exc.errno in (errno.EPERM, errno.EACCES, errno.EXDEV, errno.EISDIR, errno.ENOTDIR, errno.EOPNOTSUPP, errno.EMLINK):
                return False
            raise
        with suppress(OSError, sqlite3.Error):
            row = self.artifact(key, path)
            if row is not None and _matches(link, *row):
                return True
        link.unlink(missing_ok=True)
        return False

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

    def is_project_cache(self, root: Path) -> bool:
        return self._project_dir == root

    def _check_root(self, fd: int) -> None:
        found = os.fstat(fd)
        if (found.st_dev, found.st_ino) != self._root_id:
            raise OSError(errno.ESTALE, "Not this cache's folder", str(self.root))

    def _root_fd(self, *, create: bool = False) -> int:
        fd = self._open_cache_directory(self._project_dir or self.root, project=self._project_dir is not None, create=create)
        try:
            if not create:
                self._check_root(fd)
            return fd
        except BaseException:
            os.close(fd)
            raise

    @staticmethod
    def _open_cache_directory(base: Path, *, project: bool, create: bool) -> int:
        # Trust the caller's project or global root, never project-internal links.
        if create:
            base.mkdir(parents=True, exist_ok=True)
        flags = os.O_RDONLY | os.O_DIRECTORY
        fd = os.open(base, flags)
        try:
            if project:
                for part in (".ve", "cache"):
                    if create:
                        with suppress(FileExistsError):
                            os.mkdir(part, dir_fd=fd)
                    old, fd = fd, os.open(part, flags | os.O_NOFOLLOW, dir_fd=fd)
                    os.close(old)
            return fd
        except BaseException:
            os.close(fd)
            raise

    @staticmethod
    @contextmanager
    def existing_directory(project_dir: Path) -> Generator[int]:
        """Read project artifacts without creating the cache or opening SQLite."""
        folder = Cache._open_cache_directory(project_dir, project=True, create=False)
        try:
            yield folder
        finally:
            os.close(folder)

    @contextmanager
    def root_directory(self) -> Generator[int]:
        folder = self._root_fd()
        try:
            yield folder
        finally:
            os.close(folder)

    @contextmanager
    def delivery_directory(self, name: Literal["audio", "chunks", "delivery"], *, create: bool = False) -> Generator[int]:
        """Follow the caller's project or global root, never links below it. Pin the cache we opened."""
        with ExitStack() as stack:
            flags = os.O_RDONLY | os.O_DIRECTORY
            folder = stack.enter_context(self.root_directory())
            if create:
                with suppress(FileExistsError):
                    os.mkdir(name, dir_fd=folder)
            directory = os.open(name, flags | os.O_NOFOLLOW, dir_fd=folder)
            stack.callback(os.close, directory)
            yield directory

    def reopen(self) -> "Cache":
        """Recheck the original root before and after SQLite opens the worker connection by pathname."""
        other = object.__new__(Cache)
        other._index_id = self._index_id
        other.root, other._project_dir, other._root_id, other._root_real = self.root, self._project_dir, self._root_id, self._root_real
        try:
            folder = self._root_fd()
            try:
                other.db = other._connect(folder)
            except BaseException:
                os.close(folder)
                raise
        except OSError as exc:
            raise RedirectedCache("Cache folder changed during the render", "Render again") from exc
        try:
            os.close(folder)
        except BaseException:
            other.db.close()
            raise
        return other

    def _open_root(self, path: Path) -> tuple[int, Path]:
        """Pin the original cache directory even when the project was opened through an alias.

        Match both location and identity. The original directory may have moved inside
        a replacement cache. Never treat a link inside the cache as its root.
        """
        # Legacy alias rows lack a trustworthy root boundary. Leave them listed.
        if path.is_relative_to(self._root_real):
            return self._root_fd(), self._root_real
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
