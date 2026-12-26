"""`ve render` encodes a snapshot. Edits land meanwhile, other renders still wait."""

import fcntl
import json
import os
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
    """Call hook(pass number) after encoding, before the output is published."""
    calls = []

    original_render = renderer.render

    def install(hook):
        def render(*args, **kwargs):
            result = original_render(*args, **kwargs)
            calls.append(kwargs)
            hook(len(calls))
            return result

        monkeypatch.setattr(renderer, "render", render)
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
        assert other(project, "cache", "gc", "--max-gb", "0")["ok"]
        assert not list((project / ".ve/cache/chunks").glob("*.mp4"))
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


@pytest.fixture
def badge(ve, project):
    folder = project / ".ve/tools"
    folder.mkdir()
    (folder / "repaint.py").write_text(TOOL)
    Image.new("RGB", (80, 80), "red").save(project / "badge.png")
    ve("do", "place k1 badge.png")

    def repaint():
        assert other(project, "run", "repaint", "--trust-project-tools")["ok"]

    return repaint


def refused(ve, project, *args):
    before = {p.name for p in project.iterdir()}
    result = ve(*args, code=2)
    assert result["error"] == "An input changed while rendering"
    assert result["fix"] == "ve " + " ".join(args)
    assert {p.name for p in project.iterdir()} == before
    assert not held(project, "render.lock") and not held(project, "lock")


def test_replaced_layer_is_refused(ve, project, during, badge):
    ve(*RENDER)
    published = (project / "render.mp4").read_bytes(), (project / ".ve/last_render.json").read_bytes()

    def hook(_):
        badge()
        assert not held(project, "lock")

    calls = during(hook)
    refused(ve, project, *RENDER)
    # One pass only: a second would mix the old timeline with the new layer.
    assert len(calls) == 1
    assert published == ((project / "render.mp4").read_bytes(), (project / ".ve/last_render.json").read_bytes())
    during(lambda _: None)
    assert ve(*RENDER)["ok"] and ve("check", "--final")["data"]["render_verified"]


@pytest.mark.parametrize("old_row", [False, True])
def test_swapped_layer_never_enters_cache(ve, project, monkeypatch, badge, old_row):
    """The layer changes after the chunk key is computed and before FFmpeg reads it."""
    red = project / "badge.png"
    original, stat = red.read_bytes(), red.stat()
    quiet = md5(ve(*RENDER, "--out", "quiet.mp4")["data"]["path"])
    chunks = project / ".ve/cache/chunks"
    if old_row:
        # Rows outlive their files when chunks are deleted by hand.
        for path in chunks.iterdir():
            path.unlink()
    else:
        ve("cache", "gc", "--max-gb", "0")
    span = renderer._span
    swapped = []

    def swap_first(*args, **kwargs):
        if not swapped:
            swapped.append(badge())
        return span(*args, **kwargs)

    monkeypatch.setattr(renderer, "_span", swap_first)
    refused(ve, project, *RENDER)
    assert swapped and not list(chunks.glob("*.mp4"))
    # The original layer returns with its original stamp, so the old key applies again.
    red.write_bytes(original)
    os.utime(red, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    assert ve(*RENDER)["data"]["chunks"]["rendered"] == 2
    assert md5(project / "render.mp4") == quiet


@pytest.mark.parametrize("when", ["encode", "before keys", "link"])
def test_layer_swapped_and_restored_never_enters_cache(ve, project, monkeypatch, badge, when):
    """A blue layer is encoded, then the red one is back with its original size and modification time."""
    red = project / "badge.png"
    if when == "link":
        red = red.rename(project / "red.png")
        (project / "middle").symlink_to(red)
        (project / "badge.png").symlink_to("middle")
    original, stat = red.read_bytes(), red.stat()
    blue = project / "blue.png"
    Image.new("RGB", (80, 80), "blue").save(blue)
    blue.write_bytes(blue.read_bytes().ljust(len(original), b"\0"))
    red.write_bytes(original.ljust(blue.stat().st_size, b"\0"))
    for path in (red, blue):
        os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    original = red.read_bytes()
    quiet = md5(ve(*RENDER, "--out", "quiet.mp4")["data"]["path"])
    ve("cache", "gc", "--max-gb", "0")

    def put(color, data):
        if when == "link":
            fresh = project / "fresh"
            fresh.symlink_to(color)
            fresh.replace(project / "middle")
        else:
            red.write_bytes(data)
            os.utime(red, ns=(stat.st_atime_ns, stat.st_mtime_ns))

    name = "_chunks" if when == "before keys" else "_span"
    real = getattr(renderer, name)

    def swap(*args, **kwargs):
        put(blue, blue.read_bytes())
        try:
            return real(*args, **kwargs)
        finally:
            put(red, original)

    with monkeypatch.context() as patch:
        patch.setattr(renderer, name, swap)
        refused(ve, project, *RENDER)
    assert not list((project / ".ve/cache/chunks").glob("*.mp4"))
    ve(*RENDER)
    assert md5(project / "render.mp4") == quiet


def test_unused_files_may_change(ve, project, during):
    source = next(iter(json.loads((project / "ve.json").read_text())["sources"].values()))["path"]

    def hook(_):
        (project / f"{source}.cursor.json").write_text("[]")

    during(hook)
    assert ve(*RENDER)["ok"]


def test_broken_input_is_named(ve, project, monkeypatch, badge):
    span = renderer._span

    def truncate_first(*args, **kwargs):
        (project / "badge.png").write_bytes(b"half")
        return span(*args, **kwargs)

    monkeypatch.setattr(renderer, "_span", truncate_first)
    refused(ve, project, *RENDER)


def test_source_is_never_overwritten(ve, project):
    before = (project / "a.mp4").read_bytes()
    assert ve(*RENDER, "--out", "a.mp4", code=2)["error"] == "Would overwrite source"
    assert (project / "a.mp4").read_bytes() == before


KILL_BEFORE_RECEIPT = """
import os, signal, sys
from vedit.v2 import cli
cli.atomic = lambda *_: os.kill(os.getpid(), signal.SIGKILL)
cli.main()
"""


def test_receipt_is_bound_to_its_file(ve, project):
    ve(*RENDER)
    assert ve("check", "--final")["data"]["render_verified"]
    receipt = project / ".ve/last_render.json"
    record = receipt.read_bytes()
    # Same revision, different footage at the source, killed after publishing the output.
    media.run(["ffmpeg", "-v", "error", "-y", "-i", "a.mp4", "-vf", "negate", "-c:a", "copy", "b.mp4"])
    (project / "b.mp4").replace(project / "a.mp4")
    old = (project / "render.mp4").read_bytes()
    killed = subprocess.run([sys.executable, "-c", KILL_BEFORE_RECEIPT, *RENDER], cwd=project, capture_output=True)
    assert killed.returncode == -signal.SIGKILL
    assert (project / "render.mp4").read_bytes() != old and receipt.read_bytes() == record
    assert ve("check", "--final", code=4)["fix"] == "ve render --final"
    ve(*RENDER)
    assert ve("check", "--final")["data"]["render_verified"]
    # Receipts from before the binding cannot vouch for a file.
    legacy = json.loads(receipt.read_bytes())
    del legacy["size"], legacy["mtime_ns"]
    receipt.write_text(json.dumps(legacy))
    assert ve("check", "--final", code=4)["error"] == "Stale or missing render"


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


def test_input_replaced_after_render_fails_final(ve, project):
    Image.new("RGB", (32, 18), "red").save(project / "logo.png")
    ve("do", "place k1 logo.png")
    ve(*RENDER)
    assert ve("check", "--final")["data"]["render_verified"]
    # Same revision and output, different picture behind it. Size and modification time are kept.
    stat = (project / "logo.png").stat()
    Image.new("RGB", (32, 18), (200, 0, 0)).save(project / "logo.png")
    assert (project / "logo.png").stat().st_size == stat.st_size
    os.utime(project / "logo.png", ns=(stat.st_atime_ns, stat.st_mtime_ns))
    assert ve("check", "--final", code=4)["error"] == "Stale or missing render"
    ve(*RENDER)
    assert ve("check", "--final")["data"]["render_verified"]
    media.run(["ffmpeg", "-v", "error", "-y", "-i", "a.mp4", "-vf", "negate", "-c:a", "copy", "b.mp4"])
    (project / "b.mp4").replace(project / "a.mp4")
    assert ve("check", "--final", code=4)["error"] == "Stale or missing render"


def test_receipt_without_inputs_still_passes(ve, project):
    ve(*RENDER)
    receipt = project / ".ve/last_render.json"
    record = json.loads(receipt.read_bytes())
    assert record.pop("inputs")
    receipt.write_text(json.dumps(record))
    assert ve("check", "--final")["data"]["render_verified"]


@pytest.mark.parametrize("restore_during_scan", [False, True])
def test_final_rejects_source_change_even_with_legacy_receipt(ve, project, monkeypatch, restore_during_scan):
    ve(*RENDER)
    receipt = project / ".ve/last_render.json"
    legacy = json.loads(receipt.read_bytes())
    del legacy["inputs"]
    if not restore_during_scan:
        cli.atomic(receipt, legacy)
    measure = cli._measure_render

    def replace_source(*args):
        levels = measure(*args)
        if restore_during_scan:
            cli.atomic(receipt, legacy)
        source = project / "a.mp4"
        source.write_bytes(source.read_bytes() + b"changed")
        return levels

    monkeypatch.setattr(cli, "_measure_render", replace_source)
    assert ve("check", "--final", code=4)["error"] == "Stale or missing render"


@pytest.mark.parametrize("kind", ["fifo", "directory"])
def test_final_check_refuses_a_receipt_that_is_not_a_file(project, kind):
    receipt = project / ".ve/last_render.json"
    receipt.unlink(missing_ok=True)
    os.mkfifo(receipt) if kind == "fifo" else receipt.mkdir()
    proc = spawn(project, "check", "--final")
    try:
        result = json.loads(proc.communicate(timeout=60)[0])
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.communicate()
        pytest.fail("Final check blocked on the receipt")
    assert result["error"] == "Stale or missing render" and result["fix"] == "ve render --final"
    assert not held(project, "render.lock") and not held(project, "lock")


def test_final_rejects_replaced_output_with_original_size_and_time(ve, project):
    ve(*RENDER)
    path = project / "render.mp4"
    stat = path.stat()
    other = project / "other.mp4"
    other.write_bytes(path.read_bytes())
    os.utime(other, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    other.replace(path)
    assert ve("check", "--final", code=4)["error"] == "Stale or missing render"


def test_invalid_receipt_gives_actionable_hard_check(ve, project):
    path = project / ".ve/last_render.json"
    for data in (b"{", b"[]", b"{}", b'{"rev":3,"path":null}', b'{"rev":3,"path":"a\\u0000"}'):
        path.write_bytes(data)
        assert ve("check", "--final", code=4)["fix"] == "ve render --final"
        assert path.read_bytes() == data


def test_invalid_project_does_not_overwrite_history(ve, project):
    head = project / "ve.json"
    history = project / ".ve/history/r3.json"
    good = history.read_bytes()
    head.write_bytes(b'{"rev":3,')
    for args in (("do", "drop k2"), ("log",), ("show", "status")):
        result = ve(*args, code=2)
        assert ".ve/history" in result["fix"]
        assert head.read_bytes() == b'{"rev":3,' and history.read_bytes() == good


def test_undo_rejects_misfiled_revision(ve, project):
    history = project / ".ve/history"
    before = (project / "ve.json").read_bytes()
    (history / "r2.json").write_bytes((history / "r1.json").read_bytes())
    assert "r2" in ve("undo", "--to", "2", code=2)["error"]
    assert (project / "ve.json").read_bytes() == before
    assert not (history / "r4.json").exists()


def test_final_accepts_legacy_output_stamp(ve, project):
    ve(*RENDER)
    receipt = project / ".ve/last_render.json"
    record = json.loads(receipt.read_bytes())
    del record["output"]
    receipt.write_text(json.dumps(record))
    assert ve("check", "--final")["data"]["render_verified"]


def test_final_rechecks_receipt_after_scan(ve, project, monkeypatch):
    ve(*RENDER)
    receipt = project / ".ve/last_render.json"
    measure = cli._measure_render

    def change_receipt(*args):
        levels = measure(*args)
        receipt.write_bytes(b"{")
        return levels

    monkeypatch.setattr(cli, "_measure_render", change_receipt)
    assert ve("check", "--final", code=4)["error"] == "Stale or missing render"


def test_final_reports_changed_and_missing_files_separately(ve, project):
    ve(*RENDER)
    path = project / "render.mp4"
    path.write_bytes(path.read_bytes())
    assert ve("check", "--final", code=4)["reason"] == "Render file changed or was replaced"
    path.unlink()
    assert ve("check", "--final", code=4)["reason"] == "Render file missing or unreadable"


def test_render_points_to_matching_verification(ve, project):
    import shlex

    ve("do", "version demo")
    result = ve(*RENDER, "--alt", "demo")
    command = shlex.split(result["next"])
    assert command[0] == "ve" and command[-4:] == ["check", "--final", "--alt", "demo"]
    assert ve(*command[1:])["data"]["render_verified"]
