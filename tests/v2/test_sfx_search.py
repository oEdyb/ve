import threading
from types import SimpleNamespace

import pytest

from vedit.media import ToolFailed
from vedit.v2.tools.builtin import sfx


@pytest.fixture
def sounds(tmp_path, monkeypatch):
    folder = tmp_path / "sounds"
    folder.mkdir()
    for name, seconds in [("a_hit.wav", "0.25"), ("b_hit.mp3", "1.5"), ("c_whoosh.wav", "2"), ("d_hit.wav", "3")]:
        (folder / name).write_text(seconds)
    monkeypatch.setenv("VE_SFX_DIR", str(folder))
    return folder


def test_sfx_probes_matches_together_in_order(sounds, monkeypatch):
    started = threading.Event()
    overlapped = []

    def probe(path):
        if path.name.startswith("a"):
            # The first probe waits for the second: one after another, it never starts.
            overlapped.append(started.wait(20))
        else:
            started.set()
        return SimpleNamespace(format={"duration": path.read_text()})

    monkeypatch.setattr(sfx, "probe", probe)
    out = sfx.run(SimpleNamespace(root=sounds, dry=True), {"query": "hit", "limit": "2", "target": "1s"})
    assert overlapped == [True]
    assert out.data["matches"] == [
        dict(path=str(sounds / name), duration_s=seconds, command=f"ve do 'sfx 1s {sounds / name}'")
        for name, seconds in [("a_hit.wav", 0.25), ("b_hit.mp3", 1.5)]
    ]


def test_sfx_probe_failure_still_fails(sounds, monkeypatch):
    def probe(path):
        if path.name.startswith("b"):
            raise ToolFailed("ffprobe exited 1: bad")
        return SimpleNamespace(format={"duration": path.read_text()})

    monkeypatch.setattr(sfx, "probe", probe)
    with pytest.raises(ToolFailed, match="bad"):
        sfx.run(SimpleNamespace(root=sounds, dry=True), {})
