"""`ve render` encodes a snapshot. Edits land meanwhile, other renders still wait."""

import fcntl
import json
import signal
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import pytest
from PIL import Image

from vedit import media
from vedit.v2 import cli
from vedit.v2 import render as renderer
from vedit.v2.play import ensure_preview

VE = [sys.executable, "-m", "vedit.v2.cli"]


def spawn(root, *args):
    return subprocess.Popen([*VE, *args], cwd=root, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)


def finish(proc):
    try:
        return json.loads(proc.communicate(timeout=180)[0])
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.communicate()
        pytest.fail("Blocked by the render")


def other(root, *args):
    """Run ve as another agent. Fails instead of hanging when the render holds the edit lock."""
    return finish(spawn(root, *args))


def held(root, name):
    with (root / ".ve" / name).open("a") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
        return False


def md5(path):
    return media.run(["ffmpeg", "-v", "error", "-i", path, "-f", "framemd5", "-"]).stdout


@pytest.fixture
def during(monkeypatch):
    """Call hook(pass number) after the output exists but before the render returns."""
    calls = []

    def install(hook):
        def render(*args, **kwargs):
            result = renderer.render(*args, **kwargs)
            calls.append(kwargs)
            hook(len(calls))
            return result

        monkeypatch.setattr(cli, "render", render)
        return calls

    return install


@pytest.fixture
def ve(project, monkeypatch, capsys):
    def run(*args, code=0):
        monkeypatch.setattr(sys, "argv", ["ve", *map(str, args)])
        status = cli.main()
        result = json.loads(capsys.readouterr().out)
        assert status == code, result
        return result

    return run


RENDER = ("render", "--final", "--backend", "ffmpeg")


def test_edit_during_render(ve, project, monkeypatch):
    quiet = md5(ve(*RENDER, "--out", "quiet.mp4")["data"]["path"])
    ve("cache", "gc", "--max-gb", "0")
    span = renderer._span
    edits = []

    def edit_first(*args, **kwargs):
        if not edits:
            edits.append(other(project, "do", "drop k2", "zoom k1 2"))
        return span(*args, **kwargs)

    monkeypatch.setattr(renderer, "_span", edit_first)
    result = ve(*RENDER)
    assert edits[0]["ok"] and edits[0]["rev"] == 4
    assert result["rev"] == 3 and result["data"]["chunks"]["rendered"] == 2
    assert json.loads((project / ".ve/last_render.json").read_text())["rev"] == 3
    assert md5(project / "render.mp4") == quiet
    assert ve("check", "--final", code=4)["error"] == "Stale or missing render"
    assert ve(*RENDER)["rev"] == 4
    assert ve("check", "--final")["data"]["render_verified"]


def test_undo_during_render(ve, project, during):
    undone = []
    during(lambda _: undone.append(other(project, "undo")))
    assert ve(*RENDER)["rev"] == 3 and undone[0]["rev"] == 4
    assert ve("check", "--final", code=4)["error"] == "Stale or missing render"


def test_parallel_edits_all_kept(ve, project, during):
    def agent(i):
        return [other(project, "do", f"text 0.{i}s a{i}-{n} dur=0.2s", "--by", f"a{i}")["ok"] for n in range(2)]

    def storm(_):
        with ThreadPoolExecutor(3) as pool:
            assert all(all(oks) for oks in pool.map(agent, range(3)))

    calls = during(storm)
    assert ve(*RENDER)["rev"] == 3 and len(calls) == 1
    doc = json.loads((project / "ve.json").read_text())
    texts = {o["args"][1] for o in doc["tracks"]["texts"]}
    assert doc["rev"] == 9 and texts >= {f"a{i}-{n}" for i in range(3) for n in range(2)}


def test_renders_and_final_check_wait(ve, project, during):
    waiting = []

    def hook(_):
        assert held(project, "render.lock") and not held(project, "lock")
        waiting.extend([spawn(project, *RENDER), spawn(project, "check", "--final")])
        for proc in waiting:
            with pytest.raises(subprocess.TimeoutExpired):
                proc.wait(timeout=4)
        # Queued commands must not hold edits back either.
        assert other(project, "check")["ok"]
        assert not held(project, "lock")

    during(hook)
    assert ve(*RENDER)["ok"]
    second, check = map(finish, waiting)
    assert second["ok"] and check["data"]["render_verified"]


def test_cache_gc_during_render(ve, project, monkeypatch):
    quiet = md5(ve(*RENDER, "--out", "quiet.mp4")["data"]["path"])
    mux = renderer._mux

    def collect(*args):
        assert other(project, "cache", "gc", "--max-gb", "0")["data"]["removed_total"] == 2
        mux(*args)

    monkeypatch.setattr(renderer, "_mux", collect)
    assert ve(*RENDER)["ok"] and md5(project / "render.mp4") == quiet


def test_preview_during_render(ve, project, during):
    previews = []
    during(lambda _: previews.append(ensure_preview(project)))
    assert ve(*RENDER)["ok"] and previews[0][0].is_file()


TOOL = """
from PIL import Image
from vedit.v2.tools.registry import Result, ToolSpec

def run(ctx, params):
    Image.new("RGB", (90, 90), "blue").save(ctx.root / "badge.png")
    return Result({})

TOOL = ToolSpec("repaint", "Replace a layer in place", {}, run)
"""


def test_replaced_layer_renders_again_with_edits_held(ve, project, during):
    folder = project / ".ve/tools"
    folder.mkdir()
    (folder / "repaint.py").write_text(TOOL)
    Image.new("RGB", (80, 80), "red").save(project / "badge.png")
    ve("do", "place k1 badge.png")
    locks = []

    def hook(n):
        locks.append(held(project, "lock"))
        if n == 1:
            assert other(project, "run", "repaint", "--trust-project-tools")["ok"]

    during(hook)
    result = ve(*RENDER)
    assert locks == [False, True]
    assert result["data"]["chunks"] == dict(total=2, rendered=1, reused=1)
    mixed = md5(project / "render.mp4")
    ve("cache", "gc", "--max-gb", "0")
    during(lambda _: None)
    ve(*RENDER)
    assert md5(project / "render.mp4") == mixed


def test_words_replaced_during_render(ve, project, during):
    path = project / "words.json"
    path.write_text(json.dumps(dict(words=[dict(startSec=0.1, endSec=0.2, text="hi")])))
    ve("do", "words c0 words.json")
    calls = during(lambda _: path.write_text("{"))
    assert ve(*RENDER)["ok"] and len(calls) == 1


def test_output_used_as_layer_renders_once(ve, project, during):
    ve(*RENDER)
    ve("do", "place k1 render.mp4")
    calls = during(lambda _: None)
    assert ve(*RENDER)["ok"] and len(calls) == 1


def test_failed_render_releases_locks(ve, project, during):
    ve(*RENDER)
    receipt = (project / ".ve/last_render.json").read_bytes()

    def fail(_):
        raise media.ToolFailed("encoder")

    during(fail)
    assert ve(*RENDER, code=1)["code"] == "INTERNAL"
    assert not held(project, "render.lock") and not held(project, "lock")
    assert (project / ".ve/last_render.json").read_bytes() == receipt


@pytest.mark.parametrize("sig", [signal.SIGTERM, signal.SIGKILL])
def test_killed_render_leaves_no_lock(ve, project, sig):
    proc = spawn(project, *RENDER)
    deadline = time.monotonic() + 180
    while not (project / ".ve/cache/chunks").is_dir() and time.monotonic() < deadline:
        time.sleep(0.01)
    assert proc.poll() is None
    proc.send_signal(sig)
    proc.communicate(timeout=180)
    assert proc.returncode != 0
    assert not held(project, "render.lock") and not held(project, "lock")
    assert not (project / ".ve/last_render.json").exists()
    assert ve("do", "drop k2")["rev"] == 4
    assert ve(*RENDER)["rev"] == 4 and ve("check", "--final")["data"]["render_verified"]
