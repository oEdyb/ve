"""Join evidence on effective audio windows. Cache measurements separately from editorial IDs."""

import hashlib
import os
import sqlite3
from bisect import bisect_left
from contextlib import ExitStack, suppress
from pathlib import Path
from stat import S_ISREG
from statistics import median

import msgspec
import numpy as np

from .audio_craft import HOP, FloatArray, envelope, feature_key
from .cache import Cache, RedirectedCache, private_work
from .core.audio import RATE, PlannedAudio, planned_audio, source_time_at
from .core.flow import Words
from .core.ops import duration, effect_slot, gain_db, options
from .core.schema import Finding, Refused
from .core.timeline import CompiledTimeline

MAX_JOIN_BYTES = 4096


class Metrics(msgspec.Struct, frozen=True):
    voice_step_db: float | None
    room_step_db: float | None
    pre_onset_db: float | None
    system_cut_db: float | None
    repair: str = ""


def spec(p: PlannedAudio, key: str) -> tuple[object, ...]:
    s = p.span
    effects = [(e.op.name, e.op.args[1:], e.start - s.start, e.end - s.start, e.soft) for e in p.effects]
    return (
        key,
        s.src.role,
        s.start - s.origin,
        s.duration,
        s.shot.speed,
        s.fade_in,
        s.fade_out,
        bool(s.incoming),
        bool(s.outgoing),
        effects,
    )


def samples(p: PlannedAudio, levels: FloatArray, incoming: bool, first_hop: int = 0, last_hop: int = 300) -> list[float]:
    s = p.span
    lo, hi = s.start + s.fade_in, s.end - s.fade_out
    if incoming:
        hi = min(hi, lo + last_hop * HOP)
        lo += first_hop * HOP
    else:
        lo = max(lo, hi - last_hop * HOP)
    result: list[float] = []
    for tick in range(lo, hi - HOP + 1, HOP):
        index = int((tick + HOP // 2 - s.origin) * s.shot.speed / HOP)
        value = float(levels[index]) if 0 <= index < len(levels) else -np.inf
        for e in p.effects:
            if e.start >= tick + HOP or e.end <= tick:
                continue
            ramp = options(e.op.args).get("ramp")
            if e.op.name == "mute" or (ramp and tick < e.start + duration(ramp) * RATE):
                value = -np.inf
            elif not ramp:
                value += gain_db(e.op)
        result.append(value)
    return result if incoming else result[::-1]


def side(values: list[float]) -> tuple[float | None, float | None, float | None]:
    usable = [x for x in values if x > -95]
    if not usable:
        return None, None, None
    floor = float(np.percentile(usable, 10))
    quiet = [x for x in usable if x < floor + 8]
    room = float(np.percentile(quiet, 20)) if len(quiet) >= 25 else None
    blocks = [median(values[i : i + 5]) for i in range(0, min(len(values), 150) - 4, 5) if min(values[i : i + 5]) >= floor + 10]
    voice = median(blocks) if len(blocks) >= 6 and float(np.percentile(blocks, 90) - np.percentile(blocks, 10)) <= 12 else None
    return voice, room, floor


def delta(a: float | None, b: float | None) -> float | None:
    return round(b - a, 2) if a is not None and b is not None else None


def analyze(
    t: CompiledTimeline, words: Words, root: Path, compute: bool, selected: set[str] | None = None
) -> tuple[dict[str, Metrics], dict[str, Finding]]:
    with ExitStack() as stack:
        cache = None
        if compute:
            try:
                cache = Cache(root)
            except (RedirectedCache, OSError):
                # Compute without touching the suspect cache, including its join records.
                root = stack.enter_context(private_work(root))
                cache = Cache(root)
            stack.callback(cache.db.close)
        directory = None
        with suppress(OSError):
            directory = stack.enter_context(cache.root_directory() if cache else Cache.existing_directory(root))
        return _analyze(t, words, root, cache, directory, selected)


def _read_join(directory: int | None, name: str) -> Metrics | None:
    if directory is None:
        return None
    with suppress(OSError, msgspec.DecodeError):
        fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_NOCTTY, dir_fd=directory)
        try:
            if S_ISREG(os.fstat(fd).st_mode):
                with os.fdopen(fd, "rb", closefd=False) as stream:
                    raw = stream.read(MAX_JOIN_BYTES + 1)
                    if len(raw) <= MAX_JOIN_BYTES:
                        return msgspec.json.decode(raw, type=Metrics)
        finally:
            os.close(fd)
    return None


def _same_recording(left: PlannedAudio | None, right: PlannedAudio | None) -> bool:
    if left is None or right is None:
        return left is right
    a, b = left.span.src, right.span.src
    return a.id == b.id and abs(a.offset_s - b.offset_s) < 1 / RATE


def _analyze(
    t: CompiledTimeline, words: Words, root: Path, cache: Cache | None, directory: int | None, selected: set[str] | None
) -> tuple[dict[str, Metrics], dict[str, Finding]]:
    plans = {(p.span.shot.id, p.span.src.role == "system"): p for p in planned_audio(t)}
    records: dict[str, Metrics] = {}
    findings: dict[str, Finding] = {}
    features: dict[str, FloatArray] = {}
    folder = root / ".ve/cache"
    for i, (left, right) in enumerate(zip(t.shots, t.shots[1:], strict=False), 1):
        join = f"j{i}"
        if selected is not None and join not in selected:
            continue
        pair = [plans.get((shot.id, system)) for system in (False, True) for shot in (left, right)]
        if (
            left.source == right.source
            and left.speed == right.speed
            and abs(left.end_s - right.start_s) < 1e-6
            and all(not p or not p.effects for p in pair)
            and abs(left.audio_end_s - right.audio_start_s) < 1 / RATE
            # Restored footage can switch from cleaned dialogue to the raw mic mid-take.
            and _same_recording(pair[0], pair[1])
            and _same_recording(pair[2], pair[3])
        ):
            continue
        mic = pair[1]
        onset = None
        if mic:
            s = mic.span
            start = source_time_at(s, s.start + s.fade_in)
            transcript = words.get(right.source, [])
            pos = bisect_left(transcript, start, key=lambda w: w.start_s)
            if pos < len(transcript) and transcript[pos].start_s < source_time_at(s, s.end):
                onset = round((transcript[pos].start_s - start) * 100 / right.speed)
        try:
            keys = [feature_key(p.span.src) if p else "" for p in pair]
        except FileNotFoundError as exc:
            if cache is not None:
                raise Refused("Missing audio source", "ve show findings") from exc
            continue
        signature = [spec(p, k) if p else None for p, k in zip(pair, keys, strict=True)]
        key = hashlib.sha256(msgspec.json.encode((1, signature, onset))).hexdigest()
        path = folder / f"join-{key}.json"
        record = _read_join(directory, path.name)
        if record is None:
            if cache is None:
                continue
            windows: list[list[float]] = []
            for n, (p, k) in enumerate(zip(pair, keys, strict=True)):
                if not p:
                    windows.append([])
                    continue
                if k not in features:
                    features[k] = envelope(p.span.src, folder, cache)
                windows.append(samples(p, features[k], bool(n % 2)))
            a, b, c, d = windows
            va, ra, _ = side(a)
            vb, rb, floor = side(b)
            pre: list[float] = []
            if mic and onset is not None and onset > 4:
                pre = [x for x in samples(mic, features[keys[1]], True, max(0, onset - 35), onset - 4) if x > -95]
            blended = (pair[2] and pair[2].span.outgoing) or (pair[3] and pair[3].span.incoming)
            system = [x for x in c[:4] + d[:4] if x > -95] if not blended else []
            record = Metrics(
                delta(va, vb), delta(ra, rb), delta(floor, max(pre)) if pre else None, round(max(system), 2) if system else None
            )
            # The cache can move during the audio scan. Publish only to the original directory.
            with suppress(OSError, sqlite3.Error), cache.root_directory() as publish_dir, cache.private_work() as work:
                tmp = work / path.name
                tmp.write_bytes(msgspec.json.encode(record))
                published = tmp.lstat()
                os.replace(tmp, path.name, dst_dir_fd=publish_dir)
                if os.path.samestat(os.fstat(publish_dir), folder.lstat()):
                    cache.register(key, "join", path, published=published)
        step = record.voice_step_db
        if step is not None and abs(step) >= 5:
            manual = ("audio-fx", right.id, "microphone")
            existing = next((gain_db(op) for op in t.doc.tracks.audio_fx if effect_slot(op) == manual), 0.0)
            repair = f"audio-fx {right.id} gain={round(existing - step, 1):g}dB track=microphone"
            record = msgspec.structs.replace(record, repair=repair)
            findings[join] = Finding("SOUND_JUMP", "advisory", join, f"Voice level changes by {step:+.1f} dB", repair)
        records[join] = record
    return records, findings
