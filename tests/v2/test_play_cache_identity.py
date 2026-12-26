import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from vedit.v2 import play, play_cache
from vedit.v2.store import load


@pytest.mark.parametrize("storyboard", [False, True], ids=["preview", "storyboard"])
def test_saved_stage_media_survives_device_renumbering(project, monkeypatch, storyboard):
    def ensure():
        return play.ensure_storyboard(project) if storyboard else play.ensure_preview(project)[0]

    source = project / load(project).sources["c0"].media
    before = play_cache.file_stamp(source)
    artifact = ensure()
    assert artifact.stat().st_size > 0

    real_stat = Path.stat

    def rebooted_stat(path, *, follow_symlinks=True):
        st = real_stat(path, follow_symlinks=follow_symlinks)
        if path != source:
            return st
        return SimpleNamespace(
            st_mode=st.st_mode,
            st_size=st.st_size,
            st_mtime_ns=st.st_mtime_ns,
            st_dev=st.st_dev + 17,
            st_ino=st.st_ino,
            st_ctime_ns=st.st_ctime_ns,
        )

    monkeypatch.setattr(Path, "stat", rebooted_stat)
    assert play_cache.file_stamp(source)[2] == before[2] + 17
    monkeypatch.setattr(play, "render", lambda *a, **kw: pytest.fail("preview regenerated"))
    monkeypatch.setattr(play.inspect, "storyboard", lambda *a, **kw: pytest.fail("storyboard regenerated"))
    assert ensure() == artifact


def test_swapped_source_invalidates_saved_stage_media(project):
    doc = load(project)
    source = project / doc.sources["c0"].media
    key = play_cache.render_key(doc, root=project)
    st = source.stat()
    swap = project / "swap.mp4"
    swap.write_bytes(b"x" * st.st_size)
    os.utime(swap, ns=(st.st_atime_ns, st.st_mtime_ns))
    swap.replace(source)
    assert source.stat().st_ino != st.st_ino
    assert play_cache.render_key(doc, root=project) != key
