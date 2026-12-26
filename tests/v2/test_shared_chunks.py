"""Renders in separate processes (ve play beside ve render) encode each shared chunk once, and never wait on a stuck one for good."""

import errno
import fcntl
import json
import os
import select
import signal
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest

import vedit
from vedit import media
from vedit.v2 import cache as cache_module
from vedit.v2 import render as renderer
from vedit.v2.cache import Cache

SHOTS = 12

TIMELINE = """
from vedit.v2.core.schema import Canvas, CutItem, ProjectDoc, SourceTrack
from vedit.v2.core.timeline import compile_timeline


def timeline(path, shots):
    source = SourceTrack("c0", "screen", str(path), width=640, height=360, duration_s=6)
    step = 180 // shots
    cuts = tuple(CutItem(f"k{i + 1}", "c0", f"f{i * step}", f"f{(i + 1) * step}") for i in range(shots))
    return compile_timeline(ProjectDoc(canvas=Canvas(640, 360), sources={"c0": source}, cuts=cuts), {})
"""

# A render in its own process. All start at once, then each prints its chunk counts.
WORKER = (
    TIMELINE
    + """
import json, sys, time
from pathlib import Path
from vedit.v2 import render as renderer

root, go = Path(sys.argv[1]), Path(sys.argv[3])
renderer.CLAIM_WAIT_S = float(sys.argv[4])
t = timeline(root / "source.mp4", int(sys.argv[5]))
while not go.exists():
    time.sleep(0.01)
renderer.render(t, root / sys.argv[2], proxy=True, backend="ffmpeg", project_dir=root, on_chunks=lambda counts: print(json.dumps(counts)))
"""
)
namespace: dict[str, object] = {}
exec(TIMELINE, namespace)
timeline = namespace["timeline"]


@pytest.fixture
def root(tmp_path):
    media.run(
        [
            "ffmpeg", "-v", "error",
            "-f", "lavfi", "-i", "testsrc2=s=640x360:r=30:d=6",
            "-f", "lavfi", "-i", "sine=frequency=440:duration=6",
            "-c:v", "libx264", "-g", "300", "-shortest", tmp_path / "source.mp4",
        ]
    )  # fmt: skip
    (tmp_path / "worker.py").write_text(WORKER)
    return tmp_path


def spawn(root, name, wait=30.0):
    args = [root, f"{name}.mp4", root / "go", wait, SHOTS]
    # The vedit under test, not whichever one is installed.
    env = dict(os.environ, PYTHONPATH=str(Path(vedit.__file__).parents[1]))
    return subprocess.Popen([sys.executable, root / "worker.py", *map(str, args)], stdout=subprocess.PIPE, env=env)


def counts(proc):
    try:
        out = proc.communicate(timeout=240)[0]
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.communicate()
        pytest.fail("A render waited on another for good")
    assert proc.returncode == 0
    return json.loads(out)


def md5(path):
    return media.run(["ffmpeg", "-v", "error", "-i", path, "-f", "framemd5", "-"]).stdout


@contextmanager
def stopped_owners(root, keys):
    """Stop one owner per distinct stripe. Always reap earlier owners if another fails to start."""
    folder = root / ".ve/cache/locks"
    folder.mkdir(parents=True, exist_ok=True)
    code = (
        "import fcntl, sys, time\nf = open(sys.argv[1], 'a')\n"
        "fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)\nprint('!', flush=True)\ntime.sleep(600)"
    )
    owners = []
    try:
        for stripe in sorted({key[-2:] for key in keys}):
            path = folder / f"{stripe}.lock"
            proc = subprocess.Popen([sys.executable, "-c", code, str(path)], stdout=subprocess.PIPE)
            owners.append(proc)
            assert proc.stdout
            assert select.select([proc.stdout], [], [], 10)[0], "Lock owner did not start"
            assert proc.stdout.read(1) == b"!", "Lock owner failed to claim its stripe"
            proc.send_signal(signal.SIGSTOP)
        yield owners
    finally:
        for proc in owners:
            proc.kill()
            proc.communicate()


def test_stopped_owners_share_a_stripe(tmp_path):
    with stopped_owners(tmp_path, ["first7a", "second7a", "other42"]) as owners:
        assert len(owners) == 2
    assert all(proc.returncode is not None for proc in owners)


def test_concurrent_renders_encode_each_chunk_once(root):
    procs = [spawn(root, name) for name in ("a", "b", "c")]
    (root / "go").touch()
    results = [counts(proc) for proc in procs]
    assert all(r["total"] == SHOTS for r in results)
    # Without claims each render encodes most chunks itself.
    assert sum(r["rendered"] for r in results) == SHOTS
    assert md5(root / "a.mp4") == md5(root / "b.mp4") == md5(root / "c.mp4")


def test_stopped_owner_is_not_waited_on_for_good(root):
    t = timeline(root / "source.mp4", SHOTS)
    keys = [renderer._chunk_key(t, t.shots[3], True, "h264", e) for e in renderer._encoders("h264")]
    with stopped_owners(root, keys):
        render = spawn(root, "a", wait=1.0)
        (root / "go").touch()
        # It encodes the held chunk itself, after a bounded wait.
        assert counts(render)["rendered"] == SHOTS
    assert counts(spawn(root, "b"))["rendered"] == 0
    assert md5(root / "a.mp4") == md5(root / "b.mp4")


def test_waits_once_for_stuck_owners(root, monkeypatch):
    t = timeline(root / "source.mp4", SHOTS)
    monkeypatch.setattr(renderer, "_encoders", lambda codec: ["libx264"])
    monkeypatch.setattr(renderer, "CLAIM_WAIT_S", 0.2)
    # File timestamps change the keys. Pick two distinct lock stripes even when two shots collide.
    by_stripe = {}
    for shot in t.shots:
        key = renderer._chunk_key(t, shot, True, "h264", "libx264")
        by_stripe.setdefault(key[-2:], key)
        if len(by_stripe) == 2:
            break
    keys = list(by_stripe.values())
    assert keys[0][-2:] != keys[1][-2:]
    waits = []
    claim = Cache.claim

    def record(self, key, wait):
        if key in keys:
            waits.append(wait)
        return claim(self, key, wait)

    monkeypatch.setattr(Cache, "claim", record)
    found = []
    with stopped_owners(root, keys):
        renderer.render(t, root / "a.mp4", proxy=True, backend="ffmpeg", project_dir=root, on_chunks=found.append)
    assert found[0]["rendered"] == SHOTS
    # Both are put off without waiting. Then the first waits in vain, so the second does not wait.
    assert len(waits) == 4 and waits[0] == waits[1] == waits[3] == 0 and waits[2] > 0


def test_without_working_locks_renders_as_before(root, monkeypatch):
    def broken(handle, flags):
        raise OSError(errno.ENOLCK, "No locks available")

    # As on a network file system without a lock service. Only the cache's locks break.
    monkeypatch.setattr(cache_module, "fcntl", SimpleNamespace(flock=broken, LOCK_EX=fcntl.LOCK_EX, LOCK_NB=fcntl.LOCK_NB))
    t = timeline(root / "source.mp4", SHOTS)
    found = []
    renderer.render(t, root / "a.mp4", proxy=True, backend="ffmpeg", project_dir=root, on_chunks=found.append)
    assert found[0]["rendered"] == SHOTS


def test_second_encoder_failure_cancels_first_gpu_wait_and_retries_on_cpu(root, monkeypatch):
    from threading import Event
    from time import monotonic

    from vedit import gpu

    t = timeline(root / "source.mp4", SHOTS)
    waiting = Event()
    failed = Event()
    span = renderer._span
    monkeypatch.setattr(media, "_cpus", lambda: 2)
    monkeypatch.setattr(gpu, "lease_dir", lambda: root)
    monkeypatch.setattr(gpu, "_memory", lambda: None)
    # Force different lock stripes so both lanes start, regardless of source timestamps.
    key = renderer._chunk_key

    def striped(t, shot, *args, **kwargs):
        return key(t, shot, *args, **kwargs) + f"{shot.start_frame:02x}"

    deadline = None

    def blocked(*args):
        nonlocal deadline
        waiting.set()
        assert failed.wait(3)
        if deadline is None:
            deadline = monotonic() + 3
        assert monotonic() < deadline, "first lane still waiting after sibling failed"
        return False

    def encode(t, out, start, stop, proxy, encoder, *args, **kwargs):
        if encoder == "h264_nvenc":
            if start == 0:
                media.run(["true"], need=gpu.Need("blocked", 1))
                pytest.fail("cancelled worker launched a process")
            assert waiting.wait(3)
            failed.set()
            raise media.ToolFailed("encoder failed")
        return span(t, out, start, stop, proxy, encoder, *args, **kwargs)

    monkeypatch.setattr(renderer, "_chunk_key", striped)
    monkeypatch.setattr(renderer, "_span", encode)
    monkeypatch.setattr(gpu, "fits", blocked)
    monkeypatch.setattr(renderer, "_encoders", lambda codec: ["h264_nvenc", "libx264"])
    counts = []
    parent = media.Owner()
    with parent.owns():
        renderer.render(t, root / "fallback.mp4", True, backend="ffmpeg", on_chunks=counts.append)
    assert not parent.cancelled and not parent.pgids
    assert failed.is_set() and counts == [dict(total=SHOTS, rendered=SHOTS, reused=0)]
    assert not list(root.glob("wait-*.json")) and not list(root.glob("lease-*.json"))
    monkeypatch.setattr(renderer, "_encoders", lambda codec: ["libx264"])
    renderer.render(t, root / "serial/out.mp4", True, backend="ffmpeg")
    assert md5(root / "fallback.mp4") == md5(root / "serial/out.mp4")


@pytest.mark.parametrize("state", ["running", "queued"])
def test_preview_cancel_reaches_parallel_gpu_chunks(root, monkeypatch, state):
    from threading import Event
    from time import monotonic

    from vedit import gpu

    parent = media.Owner()
    t = timeline(root / "source.mp4", 6)
    monkeypatch.setattr(renderer, "_encoders", lambda codec: ["h264_nvenc", "libx264"])
    monkeypatch.setattr(renderer, "_chunk_key", lambda t, shot, *args, **kwargs: f"{shot.start_frame:02x}")
    monkeypatch.setattr(media, "_cpus", lambda: 2)
    monkeypatch.setattr(gpu, "lease_dir", lambda: root)
    monkeypatch.setattr(gpu, "_memory", lambda: None)
    queued = Event()
    finished = Event()
    read, write = os.pipe()
    deadline = None

    def fits(*args):
        if state == "running":
            return True
        queued.set()
        if deadline is not None:
            assert monotonic() < deadline, "superseded preview still requesting GPU"
        return False

    def encode(t, out, start, stop, proxy, encoder, *args, **kwargs):
        nonlocal deadline
        assert encoder == "h264_nvenc", "cancelled preview retried on CPU"
        if start == 0:
            tool = [sys.executable, "-c", f"import os,time; os.write({write}, b'!'); time.sleep(4)"]
            try:
                media.run(tool, pass_fds=(write,), need=gpu.Need("preview", 1, 1))
            finally:
                finished.set()
            pytest.fail("superseded preview ran to completion")
        if state == "running":
            assert select.select([read], [], [], 3)[0]
        else:
            assert queued.wait(3)
        deadline = monotonic() + 2
        parent.cancel()
        # Do not let a sibling exception cancel the pool on the parent’s behalf.
        assert finished.wait(2), "parent cancellation did not stop active worker"
        media.run(["true"])
        pytest.fail("cancelled sibling started another tool")

    monkeypatch.setattr(gpu, "fits", fits)
    monkeypatch.setattr(renderer, "_span", encode)
    try:
        with parent.owns(), pytest.raises(media.ToolStopped):
            renderer.render(t, root / "preview.mp4", True, backend="ffmpeg")
        assert deadline is not None and monotonic() < deadline
        assert not parent.pgids and not (root / "preview.mp4").exists()
        assert not list(root.glob("wait-*.json")) and not list(root.glob("lease-*.json"))
    finally:
        os.close(read)
        os.close(write)


def test_cancel_superseded_preview_during_deferred_chunk_claim(root, monkeypatch):
    parent = media.Owner()
    t = timeline(root / "source.mp4", 6)
    monkeypatch.setattr(renderer, "_encoders", lambda codec: ["h264_nvenc"])
    monkeypatch.setattr(renderer, "_chunk_key", lambda t, shot, *args, **kwargs: f"{shot.start_frame:02x}")
    monkeypatch.setattr(renderer, "CLAIM_WAIT_S", 0.1)
    monkeypatch.setattr(media, "_cpus", lambda: 2)
    attempts = 0

    def flock(handle, flags):
        nonlocal attempts
        if Path(handle.name).name == "00.lock":
            attempts += 1
            if attempts == 2:
                parent.cancel()
            raise BlockingIOError
        fcntl.flock(handle, flags)

    def span(t, out, start, *args, **kwargs):
        media.check_cancelled("chunk")
        out.write_bytes(b"chunk %d" % start)

    monkeypatch.setattr(cache_module, "fcntl", SimpleNamespace(flock=flock, LOCK_EX=fcntl.LOCK_EX, LOCK_NB=fcntl.LOCK_NB))
    monkeypatch.setattr(renderer, "_span", span)
    with parent.owns(), pytest.raises(media.ToolStopped):
        renderer.render(t, root / "preview.mp4", proxy=True, backend="ffmpeg")
    # The initial nonblocking attempt and the deferred retry. No further polls after cancellation.
    assert attempts == 2
    assert not (root / "preview.mp4").exists()


def test_chunk_claim_does_not_wait_for_a_pipe_reader(tmp_path):
    from threading import Event, Thread

    cache = Cache(tmp_path)
    folder = cache.root / "locks"
    folder.mkdir()
    pipe = folder / "00.lock"
    os.mkfifo(pipe)
    finished = Event()

    def claim():
        with cache.claim("00", 0) as claimed:
            if claimed:
                finished.set()

    worker = Thread(target=claim)
    worker.start()
    try:
        assert finished.wait(1), "zero-wait claim blocked opening a pipe"
    finally:
        # Let the original blocking open finish even on a regression.
        reader = os.open(pipe, os.O_RDONLY | os.O_NONBLOCK)
        worker.join(3)
        os.close(reader)
        cache.db.close()
    assert pipe.is_fifo()


@pytest.fixture
def stripe_cache(tmp_path):
    cache = Cache(tmp_path)
    try:
        yield cache
    finally:
        cache.db.close()


def test_new_chunk_lock_respects_regular_file_permissions(stripe_cache):
    previous = os.umask(0o022)
    try:
        with stripe_cache.claim("00", 0):
            assert (stripe_cache.root / "locks/00.lock").stat().st_mode & 0o777 == 0o644
    finally:
        os.umask(previous)


def test_pipe_reader_sees_eof_before_unlocked_encode(stripe_cache):
    pipe = stripe_cache.root / "locks/00.lock"
    pipe.parent.mkdir()
    os.mkfifo(pipe)
    reader = os.open(pipe, os.O_RDONLY | os.O_NONBLOCK)
    try:
        with stripe_cache.claim("00", 0) as claimed:
            assert claimed
            assert os.read(reader, 1) == b""
    finally:
        os.close(reader)


def test_cancel_after_claim_sleep_prevents_acquiring_freed_lock(stripe_cache, monkeypatch):
    parent = media.Owner()
    path = stripe_cache.root / "locks/00.lock"
    path.parent.mkdir()
    with path.open("a") as held:
        fcntl.flock(held, fcntl.LOCK_EX)

        def wake(_):
            parent.cancel()
            fcntl.flock(held, fcntl.LOCK_UN)

        monkeypatch.setattr(cache_module, "time", SimpleNamespace(monotonic=lambda: 0, sleep=wake))
        with parent.owns(), pytest.raises(media.ToolStopped), stripe_cache.claim("00", 1):
            pytest.fail("cancelled claim proceeded after waking")


def test_redirected_stripes_never_create_external_lock(stripe_cache, tmp_path):
    outside = tmp_path / "outside"
    outside.mkdir()
    (stripe_cache.root / "locks").symlink_to(outside)
    with stripe_cache.claim("00", 0) as claimed:
        assert claimed
        assert not list(outside.iterdir())


def test_unreadable_stripe_stat_falls_back_unlocked(stripe_cache, monkeypatch):
    path = stripe_cache.root / "locks/00.lock"
    path.parent.mkdir()
    path.touch()
    stripe = path.stat()
    stat = os.fstat

    def fail_on_file(fd):
        found = stat(fd)
        if os.path.samestat(found, stripe):
            raise OSError(errno.EIO, "cannot inspect lock")
        return found

    monkeypatch.setattr(os, "fstat", fail_on_file)
    with stripe_cache.claim("00", 0) as claimed:
        assert claimed


def test_directory_close_failure_releases_new_stripe(stripe_cache, monkeypatch):
    opened = os.open
    close = os.close
    stripe = None
    failed = False

    def track(name, *args, **kwargs):
        nonlocal stripe
        fd = opened(name, *args, **kwargs)
        if name == "00.lock":
            stripe = fd
        return fd

    def fail_directory_close(fd):
        nonlocal failed
        close(fd)
        if stripe is not None and fd != stripe and not failed:
            failed = True
            raise OSError(errno.EIO, "directory close failed")

    monkeypatch.setattr(os, "open", track)
    monkeypatch.setattr(os, "close", fail_directory_close)
    with stripe_cache.claim("00", 0) as claimed:
        assert claimed and failed and stripe is not None
        try:
            os.fstat(stripe)
        except OSError as error:
            assert error.errno == errno.EBADF
        else:
            close(stripe)
            pytest.fail("unlocked fallback leaked the stripe descriptor")
