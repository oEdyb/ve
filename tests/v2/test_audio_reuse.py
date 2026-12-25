"""The encoded soundtrack is reused only when nothing that reaches the mixer has changed."""

import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest
from msgspec.structs import fields, replace

from vedit import media
from vedit.v2 import render as renderer
from vedit.v2.cache import Cache
from vedit.v2.core.ops import FIELDS, apply_ops, parse_op
from vedit.v2.core.schema import Canvas, ProjectDoc, SourceTrack
from vedit.v2.core.timeline import Shot, compile_timeline
from vedit.v2.render import render

WAV = b"RIFF\0\0\0\0WAVE"


def edit(doc, *lines):
    return apply_ops(doc, [parse_op(line) for line in lines])[0]


def key(doc, start=0, stop=None):
    t = compile_timeline(doc, {})
    assert not [f for f in t.findings if f.sev == "hard"]
    result = renderer._audio_key(t, start, t.frames if stop is None else stop, b"")
    assert result
    return result


AUDIO = {
    "audio-fx": "audio-fx k1 gain=-3dB track=microphone ramp=300ms",
    "mute": "mute 1s dur=0.5s soft=20ms track=microphone",
    "duck": "duck 0s dur=3s depth=-9dB threshold=-30dB attack=20ms release=200ms",
    "music": "music 0.5s bed dur=2s cue=0.5s gain=-20dB fade=0.2s,0.3s",
    "sfx": "sfx 1s ding.wav dur=0.5s cue=0.1s gain=-6dB fade=0.1s,0.1s",
}
PICTURE = {
    "zoom": "zoom k1 1.5",
    "text": "text 0s Hello dur=1s",
    "hook": "hook 0s Hook dur=1s",
    "layout": "layout k1 camera",
    "cam": "cam k2 camera",
    "place": "place 0s plate.png dur=1s",
    "transition": "transition j1 dip",
}


@pytest.fixture
def doc(tmp_path, monkeypatch):
    """Paths only. Keys never decode media."""
    from vedit.v2.core.schema import AssetItem

    monkeypatch.chdir(tmp_path)
    sources = {}
    for name, role in [("c0", "screen"), ("cam", "camera"), ("mic", "microphone"), ("game", "system"), ("dialogue", "dialogue")]:
        path = tmp_path / f"{name}.mp4"
        path.write_bytes(WAV + name.encode())
        picture = dict(width=160, height=90, fps_num=30, frames=300) if role in ("screen", "camera") else {}
        group = "" if role == "dialogue" else "a"
        sources[name] = SourceTrack(name, role, str(path), duration_s=10, sha256=name, group=group, audio=role != "camera", **picture)
    for name in ("bed.wav", "ding.wav", "plate.png"):
        (tmp_path / name).write_bytes(WAV + b"one")
    doc = ProjectDoc(
        state="ingested",
        canvas=Canvas(160, 90),
        sources=sources,
        assets=dict(bed=AssetItem(str(tmp_path / "bed.wav"), "music", "")),
    )
    doc = edit(doc, "keep c0@1s c0@3s", "keep c0@4s c0@6s", "keep c0@7s c0@8s")
    return replace(doc, cuts=(replace(doc.cuts[0], dialogue_offset_s=0.0), *doc.cuts[1:]))


def test_every_track_op_is_classified():
    assert AUDIO.keys() | PICTURE.keys() == FIELDS.keys()
    assert not AUDIO.keys() & PICTURE.keys()


@pytest.mark.parametrize("line", PICTURE.values(), ids=PICTURE)
def test_picture_edits_keep_the_key(doc, line):
    doc = edit(doc, *AUDIO.values())
    assert key(edit(doc, line)) == key(doc)


@pytest.mark.parametrize("name", AUDIO)
def test_audio_ops_change_the_key(doc, name):
    """Adding the op, then changing its target or any one option, always gives a new key."""
    line = AUDIO[name]
    seen = {key(doc), key(edit(doc, line))}
    words = line.split()
    swaps = {"track": "system", "fade": "0.1s,0.2s", "gain": "-7dB", "depth": "-5dB", "threshold": "-20dB"}
    variants = [" ".join([name, "k2" if name == "audio-fx" else "0.7s", *words[2:]])]
    for i, word in enumerate(words[2:], 2):
        option, sep, _ = word.partition("=")
        if sep:
            variants.append(" ".join([*words[:i], f"{option}={swaps.get(option, '0.7s')}", *words[i + 1 :]]))
            if option not in ("dur", "gain") or name in ("music", "sfx"):
                variants.append(" ".join([*words[:i], *words[i + 1 :]]))
            if option == "dur":
                variants.append(" ".join([*words[:i], "to=2s", *words[i + 1 :]]))
        else:
            variants.append(" ".join([*words[:i], "c0.mp4", *words[i + 1 :]]))
    for variant in variants:
        seen.add(key(edit(doc, variant)))
    assert len(seen) == 2 + len(variants)


@pytest.mark.parametrize(
    "line",
    [
        "air k1 0.5s",
        "air k1 0.5s soft=30ms",
        "drop k2",
        "edge k1 end c0@2.9s",
        "edge k2 start c0@4.1s",
        "keep c0@8s c0@9s",
        "move k3 0",
        "pace k2 speed=1.25",
        "pace k2 lead=0.2s",
        "pace k1 trail=0.2s",
        "skip k1 c0@1.5s c0@2s",
    ],
)
def test_cut_ops_change_the_key(doc, line):
    assert key(edit(doc, line)) != key(doc)


def test_sources_and_project_settings_change_the_key(doc):
    def source(name, **change):
        return replace(doc, sources={**doc.sources, name: replace(doc.sources[name], **change)})

    other = str(Path("other.mp4").absolute())
    Path(other).write_bytes(WAV + b"mic")
    variants = [
        source("mic", path=other),
        source("mic", normalized_path=other),
        source("mic", sha256="new"),
        source("mic", offset_s=0.01),
        source("mic", duration_s=5),
        source("mic", role="system"),
        source("game", audio=False),
        source("dialogue", offset_s=0.01),
        replace(doc, cuts=(replace(doc.cuts[0], dialogue_offset_s=0.02), *doc.cuts[1:])),
        replace(doc, cuts=(replace(doc.cuts[0], dialogue_offset_s=None), *doc.cuts[1:])),
        replace(doc, canvas=Canvas(160, 90, 30000, 1001)),
        replace(doc, canvas=Canvas(160, 90, 60)),
    ]
    keys = [key(doc), key(doc, 0, 60), key(doc, 60, 120), key(doc, 60), *map(key, variants)]
    assert len(set(keys)) == len(keys)
    # Export size and version bookkeeping never reach the mixer.
    assert key(replace(doc, canvas=Canvas(1920, 1080), rev=9)) == keys[0]


@pytest.mark.parametrize("field", [f.name for f in fields(Shot)])
def test_every_shot_field_is_in_the_key(doc, field):
    t = compile_timeline(doc, {})
    shot = t.shots[1]
    value = getattr(shot, field)
    # Only another group's source keeps the lookup valid.
    changed = {"id": "k3", "source": "cam"}.get(field, value + 1 if not isinstance(value, str) else value)
    moved = replace(t, shots=(t.shots[0], replace(shot, **{field: changed}), t.shots[2]))
    assert renderer._audio_key(moved, 0, t.frames, b"") != renderer._audio_key(t, 0, t.frames, b"")


def test_version_changes_the_key(doc, monkeypatch):
    before = key(doc)
    monkeypatch.setattr(renderer, "AUDIO_VERSION", renderer.AUDIO_VERSION + 1)
    assert key(doc) != before


@pytest.mark.parametrize("name", ["mic.mp4", "game.mp4", "dialogue.mp4", "bed.wav", "ding.wav"])
def test_file_replaced_under_the_same_name(doc, name):
    doc = edit(doc, *AUDIO.values())
    path = Path(name)
    before, stat = key(doc), path.stat()
    path.write_bytes(WAV + path.read_bytes()[len(WAV) :][::-1])
    # Same size and same mtime, as after `cp -p`.
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    assert key(doc) != before


def test_picture_files_do_not_change_the_key(doc):
    doc = edit(doc, *AUDIO.values(), PICTURE["place"])
    before = key(doc)
    for name in ("cam.mp4", "plate.png"):
        Path(name).write_bytes(b"replaced")
    assert key(doc) == before


def test_missing_file_has_no_key(doc):
    t = compile_timeline(edit(doc, AUDIO["sfx"]), {})
    Path("ding.wav").unlink()
    assert renderer._audio_key(t, 0, t.frames, b"") is None


ID3 = b"ID3\x04\0\0\0\0\x01\x02" + bytes(130)
CONTAINERS = {
    "wav": WAV,
    "rf64": b"RF64\xff\xff\xff\xffWAVE",
    "avi": b"RIFF\0\0\0\0AVI ",
    "mp4": b"\0\0\0\x20ftypisom",
    "old mov": b"\0\0\0\x08wide\0\0\0\0",
    "matroska": b"\x1aE\xdf\xa3" + bytes(8),
    "ogg": b"OggS" + bytes(8),
    "flac": b"fLaC" + bytes(8),
    "aiff": b"FORM\0\0\0\0AIFF",
    "mp3": b"\xff\xfb\x90\x44" + bytes(8),
    "tagged mp3": ID3 + b"\xff\xfb\x90\x44",
    "adts": b"\xff\xf1\x50\x80" + bytes(8),
    "mpegts": (b"G" + bytes(187)) * 3,
}
INDIRECT = {
    "ffconcat": b"ffconcat version 1.0\nfile actual.wav\n",
    "m3u8": b"#EXTM3U\n#EXTINF:1,\nactual.ts\n",
    "tagged m3u8": ID3 + b"#EXTM3U\n#EXTINF:1,\nactual.ts\n",
    "mpd": b'<?xml version="1.0"?><MPD></MPD>',
    "sdp": b"v=0\no=- 0 0 IN IP4 127.0.0.1\n",
    "webp": b"RIFF\0\0\0\0WEBP",
    "utf-16 text": "file x".encode("utf-16"),
    "short tag": b"ID3",
    "empty": b"",
}


@pytest.mark.parametrize("name", ["mic.mp4", "ding.wav", "bed.wav"])
def test_only_self_contained_inputs_have_a_key(doc, name):
    t = compile_timeline(edit(doc, *AUDIO.values()), {})
    for kind, data in (CONTAINERS | INDIRECT).items():
        Path(name).write_bytes(data)
        assert (renderer._audio_key(t, 0, t.frames, b"") is not None) == (kind in CONTAINERS), kind


def test_special_file_has_no_key(doc):
    t = compile_timeline(edit(doc, AUDIO["sfx"]), {})
    Path("ding.wav").unlink()
    os.mkfifo("ding.wav")
    assert renderer._audio_key(t, 0, t.frames, b"") is None


@pytest.fixture
def take(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    ff = ["ffmpeg", "-v", "error", "-f", "lavfi", "-i"]
    media.run([*ff, "testsrc2=s=160x90:r=30:d=4", "-c:v", "libx264", "c0.mp4"])
    media.run([*ff, "sine=f=300:r=48000:d=4", "-af", "volume='if(lt(mod(t,1),0.6),1,0.01)':eval=frame", "mic.wav"])
    media.run([*ff, "sine=f=900:r=48000:d=4", "game.wav"])
    media.run([*ff, "sine=f=1500:r=48000:d=4", "bed.wav"])
    roles = [("c0", "screen", "c0.mp4"), ("mic", "microphone", "mic.wav"), ("game", "system", "game.wav")]
    sources = {
        name: SourceTrack(name, role, str(tmp_path / file), duration_s=4, group="a", audio=role != "screen", sha256=name)
        for name, role, file in roles
    }
    sources["c0"] = replace(sources["c0"], width=160, height=90, fps_num=30, frames=120)
    doc = ProjectDoc(state="ingested", canvas=Canvas(160, 90), sources=sources)
    monkeypatch.setattr(renderer, "_encoders", lambda codec: ["libx264"])
    return edit(
        doc, "keep c0@0s c0@1.3s", "keep c0@2s c0@3s", "mute 1s dur=0.2s", "duck 0s dur=9s", "music 0s bed.wav dur=2s gain=-20dB fade=0.2s"
    )


@pytest.fixture
def mixes(monkeypatch):
    """Count soundtracks actually encoded."""
    done = []
    run = media.run

    def spy(args, **kwargs):
        if "aac" in args:
            done.append(args[-1])
        return run(args, **kwargs)

    monkeypatch.setattr(media, "run", spy)
    return done


def export(doc, name="out.mp4", **kwargs):
    root = Path.cwd()
    return render(compile_timeline(doc, {}), root / name, backend="ffmpeg", project_dir=root, **kwargs).read_bytes()


def fresh(doc, **kwargs):
    """The same export with an empty cache."""
    root = Path.cwd() / "fresh"
    root.mkdir(exist_ok=True)
    cache = Cache(root)
    cache.evict_lru(0)
    cache.db.close()
    return render(compile_timeline(doc, {}), root / "out.mp4", backend="ffmpeg", project_dir=root, **kwargs).read_bytes()


def entries():
    return sorted(Path(".ve/cache/audio").glob("*"))


def test_soundtrack_lifecycle(take, mixes):
    first = export(take)
    assert len(mixes) == len(entries()) == 1
    assert export(take) == first
    zoomed = edit(take, "zoom k2 1.5", "text 0s Hello dur=1s")
    picture = export(zoomed)
    export(take, proxy=True)
    assert len(mixes) == 1
    assert picture == fresh(zoomed) != first
    mixes.clear()

    quieter = edit(zoomed, "audio-fx k2 gain=-6dB")
    louder = export(quieter)
    assert len(mixes) == 1
    assert louder == fresh(quieter) != picture

    mixes.clear()
    span = dict(proxy=True, start=39, end=69)
    partial = export(quieter, "part.mp4", **span)
    assert export(quieter, "part.mp4", **span) == partial
    assert len(mixes) == 1
    assert partial == fresh(quieter, **span)


def test_replaced_music_is_mixed_again(take, mixes):
    before = export(take)
    media.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "sine=f=700:r=48000:d=4", "bed.wav"])
    after = export(take)
    assert len(mixes) == 2
    assert after == fresh(take) != before


@pytest.mark.parametrize("damage", ["truncated", "empty", "zeros", "one bit", "gone"])
def test_damaged_entry_is_rebuilt(take, mixes, damage):
    good = export(take)
    [path] = entries()
    data = path.read_bytes()
    middle = data.index(b"mdat") + 2000
    flipped = data[:middle] + bytes([data[middle] ^ 1]) + data[middle + 1 :]
    if damage == "gone":
        path.unlink()
    else:
        path.write_bytes({"truncated": data[: len(data) // 2], "empty": b"", "zeros": bytes(len(data)), "one bit": flipped}[damage])
    assert export(take) == good
    assert len(mixes) == 2
    assert export(take) == good
    assert len(mixes) == 2


def test_playlist_target_is_never_stale(take, mixes):
    Path("bed.wav").rename("actual.wav")
    Path("bed.wav").write_text("ffconcat version 1.0\nfile actual.wav\n")
    before = export(take)
    media.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "sine=f=700:r=48000:d=4", "actual.wav"])
    after = export(take)
    assert entries() == []
    assert len(mixes) == 2
    assert after == fresh(take) != before


def test_gc_inside_the_lookup(tmp_path, monkeypatch):
    """Whichever file check runs first, the file is gone by the next one."""
    cache = Cache(tmp_path)
    path = cache.root / "entry"
    stat = Path.stat
    for calls in range(3):
        path.write_bytes(b"x")
        cache.register("k", "chunk", path)
        seen = []

        def vanish(self, seen=seen, calls=calls, **kwargs):
            if self == path:
                if len(seen) == calls:
                    path.unlink(missing_ok=True)
                seen.append(1)
            return stat(self, **kwargs)

        with monkeypatch.context() as patch:
            patch.setattr(Path, "stat", vanish)
            assert cache.reusable("k", path) == (calls > 0)
    cache.db.close()


def test_gc_and_verify_cover_the_soundtrack(take, mixes):
    good = export(take)
    [path] = entries()
    cache = Cache(Path.cwd())
    assert cache.verify() == []
    path.write_bytes(b"short")
    assert cache.verify() == [path.stem]
    assert path.stem in cache.evict_lru(0)
    cache.db.close()
    assert entries() == []
    assert export(take) == good
    assert len(mixes) == 2


def test_gc_during_mux_does_not_remove_the_soundtrack(take, monkeypatch):
    good = export(take)
    mux = renderer._mux

    def collect_first(*args):
        cache = Cache(Path.cwd())
        cache.evict_lru(0)
        cache.db.close()
        mux(*args)

    monkeypatch.setattr(renderer, "_mux", collect_first)
    assert export(take) == good
    assert entries() == []


def test_gc_between_lookup_and_reuse(take, mixes, monkeypatch):
    good = export(take)
    reusable = Cache.reusable

    def vanish(self, key, path):
        found = reusable(self, key, path)
        if path.suffix == ".m4a":
            path.unlink(missing_ok=True)
        return found

    monkeypatch.setattr(Cache, "reusable", vanish)
    assert export(take) == good
    assert len(mixes) == 2


def test_input_replaced_during_the_mix_is_not_cached(take, monkeypatch):
    span = renderer._span

    def swap(t, out, *args, **kwargs):
        span(t, out, *args, **kwargs)
        if out.suffix == ".wav":
            os.utime("bed.wav", ns=(1, 1))

    monkeypatch.setattr(renderer, "_span", swap)
    export(take)
    assert entries() == []


SCRIPT = """
import sys
from pathlib import Path
import msgspec
from vedit.v2 import render as r
from vedit.v2.core.schema import ProjectDoc
from vedit.v2.core.timeline import compile_timeline
r._encoders = lambda codec: ["libx264"]
doc = msgspec.json.decode(Path("doc.json").read_bytes(), type=ProjectDoc)
r.render(compile_timeline(doc, {}), Path.cwd() / sys.argv[1], backend="ffmpeg", project_dir=Path.cwd())
"""


def start(doc, name, env=None):
    import msgspec

    Path("doc.json").write_bytes(msgspec.json.encode(doc))
    return subprocess.Popen([sys.executable, "-c", SCRIPT, name], env=env)


def test_sigkill_during_encode_leaves_nothing_reusable(take, mixes, tmp_path):
    # An ffmpeg that writes half a soundtrack, then hangs.
    shim = tmp_path / "bin/ffmpeg"
    shim.parent.mkdir()
    real = subprocess.check_output(["which", "ffmpeg"], text=True).strip()
    shim.write_text(
        f'#!/bin/sh\nfor last; do :; done\ncase "$last" in\n*.m4a) printf half > "$last"; echo $$ > hung.pid; exec sleep 600;;\nesac\nexec {real} "$@"\n'
    )
    shim.chmod(0o755)
    proc = start(take, "killed.mp4", {**os.environ, "PATH": f"{shim.parent}:{os.environ['PATH']}"})
    hung = Path("hung.pid")
    try:
        deadline = time.monotonic() + 300
        while not (hung.exists() and hung.read_text().strip()):
            assert proc.poll() is None and time.monotonic() < deadline
            time.sleep(0.02)
    finally:
        proc.send_signal(signal.SIGKILL)
        proc.wait()
        if hung.exists() and hung.read_text().strip():
            os.kill(int(hung.read_text()), signal.SIGKILL)
    assert entries() == []
    assert not Path("killed.mp4").exists()
    assert export(take) == fresh(take)
    assert len(mixes) == 2


def test_concurrent_renders(take):
    procs = [start(take, f"{i}.mp4") for i in range(3)]
    assert [p.wait(timeout=600) for p in procs] == [0, 0, 0]
    good = fresh(take)
    assert all(Path(f"{i}.mp4").read_bytes() == good for i in range(3))
    [path] = entries()
    cache = Cache(Path.cwd())
    assert cache.reusable(path.stem, path)
    cache.db.close()


def test_concurrent_renders_while_gc_runs(take):
    good = export(take)
    stop = threading.Event()

    def collect():
        while not stop.is_set():
            cache = Cache(Path.cwd())
            for path in entries():
                cache.db.execute("DELETE FROM artifacts WHERE key=?", (path.stem,))
                cache.db.commit()
                path.unlink(missing_ok=True)
            cache.db.close()
            time.sleep(0.005)

    thread = threading.Thread(target=collect)
    thread.start()
    try:
        assert export(take, "again.mp4") == good
    finally:
        stop.set()
        thread.join()


def test_loaded_code_is_in_the_key(doc, monkeypatch):
    """No version to bump: every module of the running program is keyed by size and mtime."""
    files = {str(Path(m.__file__).relative_to(Path(renderer.__file__).parents[1])) for n, m in sys.modules.items() if n.startswith("vedit")}
    assert files <= {name for name, _, _ in renderer.CODE}
    before = key(doc)
    name, size, mtime = renderer.CODE[0]
    monkeypatch.setattr(renderer, "CODE", [(name, size, mtime + 1), *renderer.CODE[1:]])
    assert key(doc) != before


def test_ffmpeg_build_is_in_the_key(take, mixes, monkeypatch):
    first = export(take)
    tools = renderer._tools()
    assert b"ffmpeg version" in tools
    monkeypatch.setattr(renderer, "_tools", lambda: tools + b"upgraded")
    assert export(take) == first
    assert len(mixes) == 2


def test_new_ops_change_the_key_until_classified_as_picture(doc):
    from vedit.v2.core.schema import Op

    t = compile_timeline(edit(doc, *AUDIO.values()), {})
    before = renderer._audio_key(t, 0, t.frames, b"")
    assert PICTURE.keys() == renderer.PICTURE_OPS
    added = replace(t, pins=(*t.pins, (Op("future", ("k1",)), 0, 10)))
    assert renderer._audio_key(added, 0, t.frames, b"") != before


def test_relative_and_absolute_sources_share_a_key(doc):
    """ve play makes source paths absolute. The CLI keeps them as written, and both run in the project folder."""

    def relative(value):
        return value and os.path.relpath(value)

    sources = {k: replace(s, path=relative(s.path), normalized_path=relative(s.normalized_path)) for k, s in doc.sources.items()}
    assert all(not Path(s.path).is_absolute() for s in sources.values())
    assert key(replace(doc, sources=sources)) == key(doc)


def test_a_relative_name_that_ffmpeg_reads_as_a_url_has_no_key(doc):
    """FFmpeg opens mic.mp4 for file:mic.mp4, so stamping the file of that name would miss a change to mic.mp4."""
    Path("file:mic.mp4").write_bytes(WAV + b"other")
    Path("file:ding.wav").write_bytes(WAV + b"other")

    def has_key(doc):
        t = compile_timeline(doc, {})
        return renderer._audio_key(t, 0, t.frames, b"") is not None

    def named(path):
        return replace(doc, sources=doc.sources | {"mic": replace(doc.sources["mic"], path=path, normalized_path=None)})

    assert not has_key(named("file:mic.mp4"))
    assert has_key(named(str(Path("file:mic.mp4").resolve())))
    assert not has_key(edit(doc, "sfx 1s file:ding.wav"))


def test_render_stamps_the_file_that_ffmpeg_opens(doc):
    """FFmpeg opens ding.wav for file:ding.wav, also when a file is literally named file:ding.wav."""
    Path("file:ding.wav").write_bytes(WAV + b"decoy")
    t = compile_timeline(edit(doc, "sfx 1s file:ding.wav"), {})
    stamps = renderer.input_stamps(t)
    Path("file:ding.wav").write_bytes(WAV + b"another decoy")
    assert renderer.input_stamps(t) == stamps
    Path("ding.wav").write_bytes(WAV + b"replaced")
    assert renderer.input_stamps(t) != stamps


def test_cursor_file_of_a_url_name_is_read_by_its_own_name(doc):
    """FFmpeg opens c0.mp4 for file:c0.mp4, but ve itself reads the cursor file, under the name as written."""
    screen = replace(doc.sources["c0"], path="file:c0.mp4", normalized_path=None)
    Path("c0.mp4").write_bytes(b"picture")
    cursor = Path("file:c0.mp4.cursor.json")
    cursor.write_text('[{"timeMs": 0, "cx": 0.5, "cy": 0.5}]')
    doc = replace(doc, sources=doc.sources | {"c0": screen})
    t = compile_timeline(edit(doc, "zoom k1 2 follow=cursor"), {})

    def stamped():
        return renderer.input_stamps(t), renderer._chunk_key(t, t.shots[0], True, "h264", "libx264")

    stamps, key = stamped()
    assert None not in (stamps["c0.mp4"], stamps[str(cursor)])
    cursor.write_text('[{"timeMs": 0, "cx": 0.25, "cy": 0.5}]')
    assert stamped()[0] != stamps and stamped()[1] != key


@pytest.mark.parametrize("link", ["parent", "file", "chain"])
def test_link_moved_during_the_mix_and_back_is_not_cached(take, monkeypatch, link):
    """The mix hears B, then the link points at A again. The next render must hear A."""
    for folder, pitch in (("A", 440), ("B", 880)):
        Path(folder).mkdir()
        media.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", f"sine=f={pitch}:d=4", f"{folder}/t.wav"])
    moving, music = {"parent": ("active", "active/t.wav"), "file": ("t.wav", "t.wav"), "chain": ("inner", "outer/t.wav")}[link]
    if link == "chain":
        Path("outer").symlink_to("inner")

    def point(folder):
        fresh = Path("fresh")
        fresh.symlink_to(folder + "/t.wav" if link == "file" else folder)
        fresh.replace(moving)

    point("A")
    doc = edit(take, f"music 0s {music} dur=1s")
    t = compile_timeline(doc, {})
    stamps, key = renderer.input_stamps(t), renderer._audio_key(t, 0, t.frames, b"")
    span = renderer._span

    def swapped(*args, **kwargs):
        point("B")
        try:
            return span(*args, **kwargs)
        finally:
            point("A")

    with monkeypatch.context() as patch:
        patch.setattr(renderer, "_span", swapped)
        root = Path.cwd()
        folder = root / "work"
        folder.mkdir()
        renderer._soundtrack(t, 0, t.frames, True, root, renderer.Cache(root), folder)
    assert not entries()
    assert renderer.input_stamps(t) != stamps and renderer._audio_key(t, 0, t.frames, b"") != key


def test_a_soundtrack_that_cannot_be_removed_does_not_fail_the_render(take):
    export(take)
    (old,) = entries()
    old.unlink()
    old.mkdir()
    for gain in range(1, renderer.SOUNDTRACKS + 1):
        export(edit(take, f"audio-fx k1 gain=-{gain}dB"))
    assert old.is_dir()


def test_only_recent_soundtracks_are_kept(take, mixes):
    for gain in range(renderer.SOUNDTRACKS + 2):
        export(edit(take, f"audio-fx k1 gain=-{gain}dB"))
    assert len(entries()) == renderer.SOUNDTRACKS
    mixes.clear()
    export(edit(take, f"audio-fx k1 gain=-{renderer.SOUNDTRACKS + 1}dB"))
    export(edit(take, "audio-fx k1 gain=-0dB"))
    assert len(mixes) == 1


def test_mpegts_has_a_key(doc):
    media.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "sine=d=1", "-c:a", "mp2", "-f", "mpegts", "ding.wav"])
    assert key(edit(doc, AUDIO["sfx"]))
    Path("ding.wav").write_bytes(b"GET /\n" + bytes(400))
    t = compile_timeline(edit(doc, AUDIO["sfx"]), {})
    assert renderer._audio_key(t, 0, t.frames, b"") is None


def mov_with_alias(path, target):
    """A MOV whose audio data reference is a Macintosh alias to target, laid out as FFmpeg's dref reader expects."""
    import struct

    media.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "sine=f=300:d=1", "-c:a", "pcm_s16le", path])
    data = bytearray(path.read_bytes())

    def find(kinds, start, end, chain=()):
        while start < end:
            size, kind = struct.unpack(">I4s", data[start : start + 8])
            if kind == kinds[0]:
                chain = (*chain, start)
                inner = start + 8 + (8 if kind == b"dref" else 0)
                return chain if len(kinds) == 1 else find(kinds[1:], inner, start + size, chain)
            start += size
        raise KeyError(kinds)

    chain = find([b"moov", b"trak", b"mdia", b"minf", b"dinf", b"dref"], 0, len(data))
    entry = chain[-1] + 16
    old = struct.unpack(">I", data[entry : entry + 4])[0]
    name, full = target.encode(), b"vol:dir:" + target.encode()
    body = bytes(10) + b"\x03" + b"vol".ljust(27, b"\0") + bytes(12) + bytes([len(name)]) + name.ljust(63, b"\0")
    body += (
        bytes(16) + struct.pack(">HH", 1, 1) + bytes(16) + struct.pack(">HH", 2, len(full)) + full.ljust(len(full) + len(full) % 2, b"\0")
    )
    body += struct.pack(">hH", -1, 0)
    record = struct.pack(">I4sI", 12 + len(body), b"alis", 0) + body
    data[entry : entry + old] = record
    for box in chain:
        struct.pack_into(">I", data, box, struct.unpack(">I", data[box : box + 4])[0] + len(record) - old)
    # Growing moov is safe only after mdat: chunk offsets stay valid.
    assert find([b"mdat"], 0, len(data))[0] < chain[0]
    path.write_bytes(data)


def test_external_mov_reference_is_never_read(tmp_path):
    """The key covers only the MOV itself. FFmpeg must not follow its alias unless asked to."""
    mov, target = tmp_path / "alias.mov", tmp_path / "target.mov"
    mov_with_alias(mov, target.name)

    def decode(*extra):
        return media.run(["ffmpeg", "-v", "error", *extra, "-i", mov, "-f", "s16le", "-"], cwd=tmp_path).stdout

    with mov.open("rb") as stream:
        assert renderer._self_contained(stream)
    media.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "sine=f=900:d=1", "-c:a", "pcm_s16le", target])
    assert decode("-enable_drefs", "1")  # The alias is real.
    before = decode()
    media.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "sine=f=500:d=1", "-c:a", "pcm_s16le", target])
    assert decode() == before
    target.unlink()
    assert decode() == before


MPD = (
    '<?xml version="1.0"?><MPD xmlns="urn:mpeg:dash:schema:mpd:2011" profiles="urn:mpeg:dash:profile:isoff-on-demand:2011"'
    ' type="static" mediaPresentationDuration="PT1S" minBufferTime="PT1S"><Period><AdaptationSet mimeType="audio/mp4">'
    '<Representation id="a" bandwidth="128000" codecs="mp4a.40.2" audioSamplingRate="44100"><BaseURL>segment.mp4</BaseURL>'
    "</Representation></AdaptationSet></Period></MPD>"
)


def test_media_signature_over_a_playlist_fails_instead_of_reading_it(tmp_path):
    """FFmpeg can still pick the playlist demuxer after a signature we accept, but the signature breaks the playlist."""
    if b" dash " not in media.run(["ffmpeg", "-v", "error", "-demuxers"]).stdout:
        pytest.skip("FFmpeg built without DASH")
    media.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "sine=d=1",
            "-c:a",
            "aac",
            "-movflags",
            "+frag_keyframe+empty_moov",
            tmp_path / "segment.mp4",
        ]
    )
    path = tmp_path / "x.mp3"

    def decode():
        return media.run(["ffmpeg", "-v", "error", "-i", path, "-f", "s16le", "-"], cwd=tmp_path).stdout

    path.write_text(MPD)
    assert decode()  # A bare manifest plays the segment, whatever its extension.
    for magic in (b"\xff\xfb\x90\x44", b"OggS", b"RIFF\0\0\0\0WAVE", b"\x1aE\xdf\xa3", b"\0\0\0\x20ftypisom"):
        path.write_bytes(magic + MPD.encode())
        with path.open("rb") as stream:
            assert renderer._self_contained(stream)
        with pytest.raises(media.ToolFailed):
            decode()


def test_the_mixer_reads_only_what_is_keyed(take, monkeypatch):
    """Mix from a stand-in that holds only what the key covers. Any other read fails, and the sound must not change."""
    from types import SimpleNamespace

    t = compile_timeline(edit(take, "zoom k2 1.5", "text 0s Hello dur=1s", "audio-fx k1 gain=-3dB ramp=200ms"), {})
    root = Path.cwd()
    renderer._span(t, root / "full.wav", 0, t.frames, True, "", project_dir=root)
    plans = renderer.planned_audio(t)
    monkeypatch.setattr(renderer, "planned_audio", lambda _: plans)
    pins = tuple(pin for pin in t.pins if pin[0].name not in renderer.PICTURE_OPS)
    assert len(pins) < len(t.pins)
    doc = SimpleNamespace(canvas=replace(t.doc.canvas, width=0, height=0), assets=t.doc.assets)
    keyed = SimpleNamespace(frames=t.frames, pins=pins, doc=doc)
    renderer._span(keyed, root / "keyed.wav", 0, t.frames, True, "", project_dir=root)  # type: ignore[arg-type]
    assert Path("keyed.wav").read_bytes() == Path("full.wav").read_bytes()
