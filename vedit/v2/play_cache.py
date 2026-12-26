"""Content-addressed stage media. A preview and storyboard age out together."""

import contextlib
import fcntl
import hashlib
import os
import re
import shutil
import time
import uuid
from collections.abc import Generator, Iterable
from pathlib import Path

import msgspec
from msgspec.structs import replace

from vedit import media

from . import klippt
from .cache import file_stamp, saved_stamp
from .core.ops import versioned, zoom_follow
from .core.scene import prefers_native
from .core.schema import ProjectDoc
from .font_rules import caption_stamp

CACHE_VERSION = 9  # Music ducking changes the audio of previously cached previews.
KEY = re.compile("[0-9a-f]{12}")


def opened_media(name: str | Path) -> Path:
    """The file FFmpeg opens for a name. It reads file:mic.wav as a URL for mic.wav."""
    return Path(str(name).removeprefix("file:"))


def render_key(doc: ProjectDoc, alt: str | None = None, root: Path | None = None) -> str:
    return render_identity(doc, alt, root)[0]


def render_identity(doc: ProjectDoc, alt: str | None, root: Path | None) -> tuple[str, bool]:
    """Capture renderer availability once for both the cache key and renderer selection."""
    effective = replace(
        versioned(doc, alt), rev=0, parent_rev=None, next_id=1, counters={}, state="edited", versions={}, accepted=(), commit=None
    )
    stamps = media_stamps(root, media_paths(effective)) if root is not None else {}
    fonts = (caption_stamp(effective.tracks.texts),) if effective.tracks.texts else ()
    tracks = effective.tracks
    # Stage previews and storyboards use automatic renderer selection.
    native = ()
    if any(prefers_native(op) for lane in (tracks.zooms, tracks.cam_modes, tracks.texts) for op in lane):
        native = (klippt.available() is not None,)
    key = hashlib.sha256(msgspec.json.encode((CACHE_VERSION, effective, stamps, *fonts, *native))).hexdigest()[:12]
    return key, any(native)


def media_paths(doc: ProjectDoc) -> set[str]:
    """Files whose replacement changes the preview of this version."""
    paths = {asset.path for asset in doc.assets.values()}
    paths.update(asset_refs(doc) - doc.assets.keys())
    # Separate previews made before plate_input preserved explicit local paths.
    paths = {name if media.literal_protocol_path(name) else str(opened_media(name)) for name in paths}
    # Stage state for the current edit skips digest verification, even for hashed sources.
    paths.update(s.media for s in doc.sources.values())
    paths.update(s.words_path for s in doc.sources.values() if s.words_path)
    if any(zoom_follow(op) == "cursor" for op in doc.tracks.zooms):
        paths.update(s.path + ".cursor.json" for s in doc.sources.values())
    return paths


def media_stamps(root: Path, paths: Iterable[str]) -> dict[str, tuple[int, ...] | None]:
    stamps: dict[str, tuple[int, ...] | None] = {}
    for name in sorted(paths):
        try:
            stamps[name] = saved_stamp(file_stamp(root / name))
        except OSError:
            stamps[name] = None
    return stamps


def asset_refs(doc: ProjectDoc) -> set[str]:
    tracks = doc.tracks
    return {op.args[1] for op in (*tracks.overlays, *tracks.sfx, *tracks.music) if op.name in ("place", "sfx", "music")}


def artifact(root: Path, key: str, *, storyboard: bool = False) -> Path:
    if not KEY.fullmatch(key):
        raise ValueError("Invalid render key")
    return root / ".ve/play" / (f"storyboard-{key}.jpg" if storyboard else f"preview-{key}.mp4")


@contextlib.contextmanager
def locked(root: Path) -> Generator[None]:
    (root / ".ve").mkdir(exist_ok=True)
    with (root / ".ve/play.lock").open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        yield


def touch(path: Path) -> None:
    with contextlib.suppress(FileNotFoundError):
        os.utime(path, None)


@contextlib.contextmanager
def publish(root: Path, target: Path) -> Generator[Path]:
    folder = target.parent / "tmp" / uuid.uuid4().hex
    with contextlib.ExitStack() as stack:
        with locked(root):
            folder.mkdir(parents=True)
            stack.callback(shutil.rmtree, folder, ignore_errors=True)
            marker = stack.enter_context((folder / ".active").open("x"))
            fcntl.flock(marker, fcntl.LOCK_EX)
        try:
            temporary = folder / target.name
            yield temporary
            with locked(root):
                temporary.replace(target)
        finally:
            with locked(root):
                stack.close()


def _active(folder: Path) -> bool:
    # Age cannot distinguish a slow writer from a killed one. A dead process drops its lock.
    try:
        with open(folder / ".active", "rb", opener=lambda name, flags: os.open(name, flags | os.O_NONBLOCK)) as marker:
            fcntl.flock(marker, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        return True
    except OSError:
        pass
    return False


def prune(root: Path, keep_keys: Iterable[str] = (), max_groups: int = 8, max_bytes: int = 2 * 1024**3) -> list[str]:
    folder = root / ".ve/play"
    keep = set(keep_keys)
    removed: list[str] = []
    groups: dict[str, list[Path]] = {}
    newest: dict[str, int] = {}
    sizes: dict[str, int] = {}

    def remove(path: Path) -> None:
        if path.is_dir() and not path.is_symlink():
            shutil.rmtree(path)
        else:
            path.unlink()
        removed.append(str(path.relative_to(root / ".ve")))

    with locked(root):
        tmp = folder / "tmp"
        if tmp.is_dir() and not tmp.is_symlink():
            for child in sorted(tmp.iterdir()):
                if child.is_symlink():
                    continue
                if (child.is_dir() and not any(child.iterdir())) or (child.stat().st_mtime < time.time() - 86400 and not _active(child)):
                    remove(child)
            if not any(tmp.iterdir()):
                remove(tmp)
        for pattern in ("preview-*.mp4", "storyboard-*.jpg"):
            for path in sorted(folder.glob(pattern)):
                key = path.stem.partition("-")[2]
                if not KEY.fullmatch(key):
                    remove(path)
                    continue
                stat = path.stat()
                groups.setdefault(key, []).append(path)
                newest[key] = max(newest.get(key, 0), stat.st_mtime_ns)
                sizes[key] = sizes.get(key, 0) + stat.st_size
        total = sum(sizes.values())
        for key in sorted(groups.keys() - keep, key=lambda k: (newest[k], k)):
            if len(groups) <= max_groups and total <= max_bytes and max_bytes > 0:
                break
            for path in groups.pop(key):
                remove(path)
            total -= sizes[key]
    return removed
