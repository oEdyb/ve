"""Fontconfig rules shared by caption selection and the two picture caches."""

import hashlib
import os
from functools import cache, lru_cache
from pathlib import Path

from vedit import media

from .core.ops import text_content
from .core.schema import Op, Refused


@cache
def caption_rules() -> tuple[str, bool]:
    """Only share an ASCII face if no active rule can test the requested charset."""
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


@cache
def _ascii_font() -> str | None:
    if not caption_rules()[1]:
        return None
    # Only reuse the unconstrained winner if it covers all printable ASCII.
    path, _, coverage = _match("sans:bold", "%{file}\n%{charset}").partition("\n")
    if "20-7e" in coverage.split():
        return path
    return None


@lru_cache(maxsize=128)
def _font(charset: str) -> str:
    """Find the bold sans face that covers the most characters in this caption."""
    return _match(f"sans:bold:charset={charset}", "%{file}")


def font_path(text: str) -> str:
    if text.isascii() and all(c.isprintable() or c.isspace() for c in text) and (font := _ascii_font()):
        return font
    return _font(" ".join(sorted({f"{ord(c):x}" for c in text if not c.isspace()})))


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
            stat = os.stat(path)
            stamp = stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns
            digest.update(str(stamp).encode())
        return digest.hexdigest()
    except media.ToolStopped:
        raise
    except (OSError, media.ToolFailed):
        return None


@lru_cache(maxsize=8)
def _faces(captions: tuple[Op, ...]) -> dict[Op, str]:
    # Keep one lazy selection per text track. Resolving each shot independently
    # would churn the per-charset cache on a timeline with 129 different titles.
    return {}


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
                stat = Path(path).stat()
            except OSError:
                files.append((path, None))
                continue
            files.append((path, stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns))
        return caption_rules(), paths, files
    except media.ToolStopped:
        raise
    except (OSError, Refused, media.ToolFailed):
        # Keep snapshot inspection available when font selection fails.
        return caption_rules(), None
