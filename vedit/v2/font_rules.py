"""Fontconfig rules shared by caption selection and the two picture caches."""

import hashlib
import os
import re
from functools import cache, lru_cache
from pathlib import Path
from threading import Lock

from vedit import media

from .core.ops import text_content
from .core.schema import Op, Refused


@cache
def caption_rules() -> tuple[str, bool]:
    """Only share a face if no active rule can test the requested charset."""
    try:
        listing = media.run(["fc-conflist"]).stdout.decode().splitlines()
        paths = [Path(row[2:].split(": ", 1)[0]) for row in listing if row.startswith("+ ")]
        if paths and all(path.is_absolute() and path.is_file() for path in paths):
            rules = b"\0".join(path.read_bytes() for path in paths)
            return hashlib.sha256(rules).hexdigest(), b"charset" not in rules.lower()
    except media.ToolStopped:
        raise
    except (OSError, UnicodeError, media.ToolFailed):
        pass
    # fc-match can still select each caption individually on older installations.
    return "unknown", False


def _match(pattern: str, fmt: str) -> str:
    try:
        return media.run(["fc-match", "-f", fmt, pattern]).stdout.decode()
    except FileNotFoundError as e:
        raise Refused("Text needs fc-match to find a font", "Install fontconfig") from e


_LATIN_MARKS_END = 0x036F


@cache
def _default_font() -> tuple[str, set[str]] | None:
    """A fully covering winner stays first when adding a charset under the same rules."""
    if not caption_rules()[1]:
        return None
    try:
        path, _, coverage = _match("sans:bold", "%{file}\n%{charset}").partition("\n")
    except media.ToolStopped:
        raise
    except (UnicodeError, media.ToolFailed):
        return None
    if not path or "\x00" in path or "\n" in coverage:
        return None
    covered: set[str] = set()
    previous = -1
    for token in coverage.split():
        if not re.fullmatch(r"[0-9a-f]{1,6}(-[0-9a-f]{1,6})?", token):
            return None
        first, _, last = token.partition("-")
        start, end = int(first, 16), int(last or first, 16)
        if not previous < start <= end <= 0x10FFFF:
            return None
        covered.update(map(chr, range(start, min(end, _LATIN_MARKS_END) + 1)))
        previous = end
    return (path, covered) if covered else None


@lru_cache(maxsize=128)
def _font(charset: str) -> str:
    """Find the bold sans face that covers the most characters in this caption."""
    return _match(f"sans:bold:charset={charset}", "%{file}")


def font_path(text: str) -> str:
    chars = {c for c in text if not c.isspace()}
    if all(ord(c) <= _LATIN_MARKS_END and c.isprintable() for c in chars):
        default = _default_font()
        if default and chars <= default[1]:
            return default[0]
    return _font(" ".join(sorted(f"{ord(c):x}" for c in chars)))


@cache
def _inventory() -> str | None:
    """Fingerprint all installed candidates once, independently of the caption count."""
    if caption_rules()[0] == "unknown":
        return None
    try:
        # --all preserves preference order and includes faces that add no new glyphs.
        listing = media.run(["fc-match", "--all", "-f", "%{file}\n", "sans:bold"]).stdout
        if not listing:
            return None
        digest = hashlib.sha256(listing)
        for key in ("FC_LANG", "LC_ALL", "LC_CTYPE", "LANG"):
            digest.update(os.fsencode(os.getenv(key, "")) + b"\0")
        for path in dict.fromkeys(listing.splitlines()):
            digest.update(str(media.saved_identity(Path(os.fsdecode(path)))).encode())
        return digest.hexdigest()
    except media.ToolStopped:
        raise
    except (OSError, media.ToolFailed):
        return None


class _TrackFaces:
    """Reuse the same track without rehashing every caption for each chunk."""

    def __init__(self) -> None:
        self._recent: list[tuple[tuple[Op, ...], dict[Op, str]]] = []
        self._lock = Lock()

    def __call__(self, captions: tuple[Op, ...]) -> dict[Op, str]:
        with self._lock:
            for i, (track, faces) in enumerate(self._recent):
                if track is captions:
                    if i:
                        self._recent.insert(0, self._recent.pop(i))
                    return faces

            # Reloaded projects can have equal tracks in a fresh tuple.
            for i, (track, _) in enumerate(self._recent):
                if track == captions:
                    _, faces = self._recent.pop(i)
                    break
            else:
                faces = {}
            self._recent.insert(0, (captions, faces))
            del self._recent[8:]
            return faces

    def cache_clear(self) -> None:
        with self._lock:
            self._recent.clear()


_faces = _TrackFaces()


def caption_stamp(captions: tuple[Op, ...], single: Op | None = None) -> tuple[object, ...]:
    if inventory := _inventory():
        return caption_rules(), inventory
    # If the inventory is unavailable, identify the individual selected faces.
    try:
        faces = _faces(captions)
        paths: list[str] = []
        for op in (single,) if single else captions:
            if op not in faces:
                faces[op] = font_path(text_content(op))
            paths.append(faces[op])
        files: list[tuple[object, ...]] = []
        for path in dict.fromkeys(paths):
            try:
                identity = media.saved_identity(Path(path))
            except OSError:
                files.append((path, None))
                continue
            files.append((path, *identity))
        return caption_rules(), paths, files
    except media.ToolStopped:
        raise
    except (OSError, Refused, media.ToolFailed):
        # Keep snapshot inspection available when font selection fails.
        return caption_rules(), None
