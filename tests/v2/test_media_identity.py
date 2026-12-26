import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from vedit import media
from vedit.v2 import audio_craft, probe
from vedit.v2.cache import Cache
from vedit.v2.core.schema import SourceTrack


@pytest.mark.parametrize("change", ["rewrite", "replace", "retarget"])
def test_same_size_and_mtime_do_not_preserve_analysis(tmp_path, monkeypatch, change):
    original, other = tmp_path / "a.mp4", tmp_path / "b.mp4"
    original.write_bytes(b"a")
    other.write_bytes(b"b")
    for item in (original, other):
        os.utime(item, (1, 1))
    path = tmp_path / "active.mp4"
    path.symlink_to(original)
    src = SourceTrack("c0", "camera", str(path), sha256=media.sha256(path))
    monkeypatch.setattr(probe, "_cuda", lambda: True)

    def format_probe(args, **kwargs):
        if args[0] == "ffprobe" and "-read_intervals" in args:
            return SimpleNamespace(
                stdout=b'{"format":{"format_name":"mov,mp4","start_time":"0"},'
                b'"streams":[{"start_time":"0","time_base":"1/90000"}],'
                b'"packets":[{"pts_time":"1","flags":"K"},{"pts_time":"4"}]}'
            )
        fmt = "yuv420p" if path.read_bytes() == b"a" else "yuv422p"
        return SimpleNamespace(stdout=('{"streams":[{"codec_name":"h264","pix_fmt":"' + fmt + '"}]}').encode())

    monkeypatch.setattr(media, "run", format_probe)

    def analyze():
        return audio_craft.feature_key(src), probe.gpu_format(str(path)), probe.seek_before(path, 5, 6, 30, src.sha256)

    key, fmt, seek = analyze()
    assert (fmt, seek) == ("yuv420p", 3)
    if change == "rewrite":
        original.write_bytes(b"b")
        os.utime(original, (1, 1))
    elif change == "replace":
        other.replace(original)
    else:
        path.unlink()
        path.symlink_to(other)
    new, fmt, seek = analyze()
    assert (new != key, fmt, seek) == (True, "", 0)


def test_failed_room_publish_drops_partial_file(tmp_path, monkeypatch):
    cache = Cache(tmp_path)
    src = tmp_path / "mic"
    src.touch()

    def analysis(args, **kwargs):
        log = args[args.index("-af") + 1].split("file=")[-1]
        (tmp_path / log).write_text("lavfi.astats.Overall.RMS_level=-50\n")

    def interrupt(*args):
        raise KeyboardInterrupt

    monkeypatch.setattr(media, "run", analysis)
    monkeypatch.setattr(Path, "replace", interrupt)
    with pytest.raises(KeyboardInterrupt):
        audio_craft.envelope(SourceTrack("mic", "microphone", str(src)), tmp_path, cache)
    assert not list(cache.root.glob("room-*"))
    cache.db.close()


def test_room_analysis_removes_untracked_metadata_on_success_and_failure(tmp_path, monkeypatch):
    cache = Cache(tmp_path)
    src = tmp_path / "mic"
    src.touch()

    def analysis(args, cwd, **kwargs):
        log = args[args.index("-af") + 1].split("file=")[-1]
        (cwd / log).write_text("lavfi.astats.Overall.RMS_level=-50\n")
        if fail:
            raise media.ToolFailed("interrupted")

    monkeypatch.setattr(media, "run", analysis)
    try:
        for fail in (True, False):
            track = SourceTrack("mic", "microphone", str(src))
            if fail:
                with pytest.raises(media.ToolFailed):
                    audio_craft.envelope(track, cache.root, cache)
            else:
                assert audio_craft.envelope(track, cache.root, cache).tolist() == [-50.0]
            assert not list(cache.root.rglob("*.txt"))
    finally:
        cache.db.close()


def test_saved_identities_survive_device_number_change(tmp_path, monkeypatch):
    import json

    from vedit.v2 import cli
    from vedit.v2.cache import file_stamp, saved_stamp
    from vedit.v2.core.schema import PRESETS
    from vedit.v2.core.timeline import compile_timeline

    media_file = tmp_path / "source.mp4"
    media_file.write_bytes(b"media")
    chunk = tmp_path / "chunk.mp4"
    chunk.write_bytes(b"chunk")
    cfr = tmp_path / "cfr.mp4"
    cfr.write_bytes(b"cfr")
    out = tmp_path / "final.mp4"
    out.write_bytes(b"final")

    src = SourceTrack("c0", "camera", str(media_file), sha256=media.sha256(media_file))
    key_before = audio_craft.feature_key(src)

    cache = Cache(tmp_path)
    cache.register("chunk-1", "chunk", chunk)
    cache.register("cfr-1", "cfr", cfr, pinned=True)

    stamp_before = file_stamp(out)
    receipt = tmp_path / "last_render.json"
    receipt.write_text(
        json.dumps(
            dict(
                rev=1,
                path=str(out),
                alt=None,
                proxy=False,
                size=stamp_before[0],
                mtime_ns=stamp_before[1],
                output=list(saved_stamp(stamp_before)),
                inputs={},
            )
        )
    )
    timeline = compile_timeline(PRESETS["youtube"], {})

    real_stat = Path.stat
    watched = {media_file, chunk, cfr, out}

    def rebooted_stat(self, *, follow_symlinks=True):
        st = real_stat(self, follow_symlinks=follow_symlinks)
        if self in watched:
            return SimpleNamespace(
                st_mode=st.st_mode,
                st_ino=st.st_ino,
                st_dev=st.st_dev + 17,
                st_size=st.st_size,
                st_mtime_ns=st.st_mtime_ns,
                st_ctime_ns=st.st_ctime_ns,
            )
        return st

    monkeypatch.setattr(Path, "stat", rebooted_stat)
    try:
        assert audio_craft.feature_key(src) == key_before
        assert cache.reusable("chunk-1", chunk)
        assert cache.reusable("cfr-1", cfr)
        assert cache.verify() == []
        checked_path, checked_stamp, _ = cli._checked_output(receipt, 1, None, timeline)
        assert checked_path == out
        assert checked_stamp[2] == stamp_before[2] + 17
    finally:
        cache.db.close()
