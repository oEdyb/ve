import hashlib
import shutil
import sqlite3
from collections.abc import Callable
from contextlib import closing, suppress
from functools import lru_cache
from pathlib import Path
from typing import TypeVar

import msgspec
import numpy as np
import numpy.typing as npt

from vedit import media
from vedit.v2.cache import Cache, file_stamp
from vedit.v2.store import atomic


def _decoder() -> tuple[str, tuple[int, ...], str]:
    exe = shutil.which("ffmpeg")
    if not exe:
        raise FileNotFoundError("ffmpeg")
    return exe, file_stamp(Path(exe)), media.tool_env().get("LD_LIBRARY_PATH", "")


@lru_cache(maxsize=4)
def _build(decoder: tuple[str, tuple[int, ...], str]) -> bytes:
    return media.run([decoder[0], "-version"]).stdout


def decoder_identity() -> bytes:
    decoder = _decoder()
    return msgspec.json.encode((decoder, np.__version__, _build(decoder)))


def _recording(path: Path) -> tuple[int, ...] | None:
    # A playlist can be named .wav. Trust only local WAVE and ISO media
    # with a leading file-type box (FFmpeg disables external drefs).
    if ":" in str(path).partition("/")[0] or not path.is_file():
        return None
    stamp = file_stamp(path)
    with path.open("rb") as stream:
        head = stream.read(12)
    wave = head[:4] in (b"RIFF", b"RF64", b"BW64") and head[8:] == b"WAVE"
    iso = head[4:8] == b"ftyp" and 16 <= int.from_bytes(head[:4], "big") <= stamp[0]
    return stamp if wave or iso else None


Scalar = TypeVar("Scalar", np.float32, np.float64)


def measurements(
    path: Path,
    root: Path,
    kind: str,
    spec: object,
    dtype: np.dtype[Scalar],
    measure: Callable[[], npt.NDArray[Scalar]],
    *,
    pinned: Path | None = None,
) -> npt.NDArray[Scalar]:
    """Reuse exact measurements only while both the local recording and decoder are unchanged."""
    recording = pinned or path
    try:
        stamp = _recording(recording)
    except OSError:
        stamp = None
    if stamp is None:
        return measure()
    try:
        decoder = _decoder()
        identity = msgspec.json.encode((spec, str(path), stamp, decoder, np.__version__, _build(decoder)))
        key = f"{kind}-" + hashlib.sha256(identity).hexdigest()
        cache = Cache(root)
    except media.ToolStopped:
        raise
    except (OSError, sqlite3.Error, media.ToolFailed):
        return measure()

    with closing(cache.db):
        dest = cache.root / f"{key}.json"
        with suppress(OSError, sqlite3.Error, msgspec.DecodeError, ValueError):
            if cache.reusable(key, dest):
                digest, raw = msgspec.json.decode(dest.read_bytes(), type=tuple[str, bytes])
                if (
                    (kind != "motion" or len(raw) >= 8)
                    and len(raw) % dtype.itemsize == 0
                    and hashlib.sha256(key.encode() + raw).hexdigest() == digest
                    and file_stamp(recording) == stamp
                    and _decoder() == decoder
                ):
                    if kind == "motion":
                        count = int.from_bytes(raw[:8], "little")
                        raw = raw[8:]
                        values = np.frombuffer(raw, dtype=dtype)
                        if count != values.size or not np.all((values >= 0) & (values <= 255)):
                            raise ValueError("Invalid cached motion")
                    else:
                        values = np.frombuffer(raw, dtype=dtype)
                    cache.touch([key])
                    return values

        values = measure()
        with suppress(OSError, sqlite3.Error):
            if file_stamp(recording) == stamp and _decoder() == decoder:
                raw = values.astype(dtype, copy=False).tobytes()
                if kind == "motion":
                    # Store the actual count, since short recordings can end before the requested interval.
                    raw = values.size.to_bytes(8, "little") + raw
                atomic(dest, (hashlib.sha256(key.encode() + raw).hexdigest(), raw))
                cache.register(key, kind, dest)
        return values
