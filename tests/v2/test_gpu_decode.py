import hashlib
import os
from pathlib import Path

import pytest

from vedit import gpu, media
from vedit.v2 import play_cache
from vedit.v2 import probe as prober
from vedit.v2 import render as renderer
from vedit.v2.core.schema import Canvas, CutItem, ProjectDoc, SourceTrack
from vedit.v2.core.timeline import compile_timeline
from vedit.v2.probe import grid, probe
from vedit.v2.render import render


def _source(path: Path, codec: str, pix_fmt: str) -> Path:
    encode = (
        ["-c:v", "libx264", "-bf", "3", "-g", "45"] if codec == "h264" else ["-c:v", "libx265", "-x265-params", "log-level=error:keyint=45"]
    )
    media.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc2=s=320x180:r=30:d=3", *encode, "-pix_fmt", pix_fmt, path])
    return path


def _timeline(path: Path):
    doc = ProjectDoc(
        canvas=Canvas(320, 180),
        sources={"c0": SourceTrack("c0", "screen", str(path), width=320, height=180, duration_s=3)},
        # The second cut starts between keyframes.
        cuts=(CutItem("k1", "c0", "f0", "f20"), CutItem("k2", "c0", "f53", "f80")),
    )
    return compile_timeline(doc, {})


def _spy(monkeypatch) -> list[bool]:
    run = media.run
    decoded: list[bool] = []

    def spy(args, **kwargs):
        if "-an" in args:
            decoded.append("-hwaccel" in args)
        return run(args, **kwargs)

    monkeypatch.setattr(media, "run", spy)
    return decoded


def _attempts(monkeypatch, tmp_path) -> list[tuple[bool, Path | None]]:
    """Encode chunks with libx264 in place of NVENC, so the GPU-first path runs with NVDEC alone.

    Records each chunk run: whether it decoded on the GPU and, if FFmpeg succeeded, a copy of its output from before any retry.
    libx264 encodes the same frames to the same bytes, so equal copies mean equal pictures.
    """
    run = media.run
    attempts: list[tuple[bool, Path | None]] = []

    def cpu_encoder(args, **kwargs):
        if "-an" not in args:
            return run(args, **kwargs)
        args = list(args)
        if "-cq" in args:
            args[args.index("-c:v") + 1] = "libx264"
            args[args.index("-cq")] = "-crf"
            args[args.index("p2")] = "veryfast"
        done = run(args, **kwargs)
        copy = tmp_path / f"attempt-{len(attempts)}.mp4"
        copy.write_bytes(Path(args[-1]).read_bytes())
        attempts.append(("-hwaccel" in args, copy))
        return done

    monkeypatch.setattr(media, "run", cpu_encoder)
    return attempts


@pytest.mark.skipif(not Path("/dev/nvidia0").exists() or not prober._cuda(), reason="needs NVDEC")
@pytest.mark.parametrize(
    ("codec", "pix_fmt", "on_gpu"),
    [("h264", "yuv420p", True), ("h264", "yuvj420p", True), ("hevc", "yuv420p10le", True), ("h264", "yuv422p", False)],
)
def test_gpu_decode_gives_the_same_frames(tmp_path, monkeypatch, codec, pix_fmt, on_gpu):
    t = _timeline(_source(tmp_path / f"{codec}-{pix_fmt}.mp4", codec, pix_fmt))
    decoded = _spy(monkeypatch)
    hashes = []
    for nvdec in (False, True):
        out = tmp_path / f"{nvdec}.mp4"
        # libx264 encodes the same frames to the same bytes, so this compares the decoded pictures.
        renderer._encode(t, out, 0, t.frames, True, "libx264", chunk=True, nvdec=nvdec)
        hashes.append(hashlib.sha256(out.read_bytes()).hexdigest())
    assert decoded == [False, on_gpu]
    assert hashes[0] == hashes[1]


@pytest.mark.skipif(not Path("/dev/nvidia0").exists() or not prober._cuda(), reason="needs NVDEC")
@pytest.mark.parametrize("later", ["yuv420p10le", "yuv444p"])
def test_gpu_decode_follows_a_format_change_like_the_cpu(tmp_path, monkeypatch, later):
    # Joined recordings can switch picture format partway. The CPU filters convert the new frames where they scale them.
    parts = []
    for i, (pattern, pix_fmt) in enumerate((("testsrc2", "yuv420p"), ("smptehdbars", later))):
        parts.append(tmp_path / f"{i}.ts")
        hevc = ["-c:v", "libx265", "-x265-params", "log-level=error:keyint=30", "-pix_fmt", pix_fmt]
        media.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", f"{pattern}=s=320x180:r=30:d=2", *hevc, parts[-1]])
    listing = tmp_path / "list.txt"
    listing.write_text("".join(f"file {p.name}\n" for p in parts))
    path = tmp_path / "joined.ts"
    media.run(["ffmpeg", "-v", "error", "-f", "concat", "-safe", "0", "-i", listing, "-c", "copy", path])
    assert prober.gpu_format(str(path)) == "yuv420p"
    doc = ProjectDoc(
        canvas=Canvas(320, 180),
        sources={"c0": SourceTrack("c0", "screen", str(path), width=320, height=180, duration_s=4)},
        cuts=(CutItem("k1", "c0", "f30", "f90"),),
    )
    t = compile_timeline(doc, {})
    attempts = _attempts(monkeypatch, tmp_path)
    cpu, out = tmp_path / "cpu.mp4", tmp_path / "out.mp4"
    renderer._encode(t, cpu, 0, t.frames, True, "h264_nvenc", chunk=True)
    renderer._span(t, out, 0, t.frames, True, "h264_nvenc", chunk=True)
    (_, reference), (on_gpu, first), *retry = attempts
    assert on_gpu
    # The GPU run itself gives the CPU's pictures: its frames reach the filters as decoded.
    assert first.read_bytes() == reference.read_bytes()
    # FFmpeg also reports the join's missing references, so the chunk is then decoded again on the CPU.
    assert [hw for hw, _ in retry] == [False]
    assert out.read_bytes() == cpu.read_bytes()


def test_gpu_decode_failure_retries_on_cpu_with_same_encoder(tmp_path, monkeypatch):
    path = _source(tmp_path / "source.mp4", "h264", "yuv420p")
    run = media.run
    attempts = []

    def simulate(args, **kwargs):
        if "-an" in args:
            i = args.index("-c:v") + 1
            attempts.append((args[i], "-hwaccel" in args))
            if attempts == [("h264_nvenc", True)]:
                raise media.ToolFailed("CUDA decoder unavailable")
            # Run anywhere: encode on the CPU and decode on the CPU, keeping the format filter NVDEC needs.
            args = [a for a in args if a not in ("-hwaccel", "cuda")]
            if "-cq" in args:
                args[args.index("-c:v") + 1] = "libx264"
                args[args.index("-cq")] = "-crf"
                args[args.index("p2")] = "veryfast"
        return run(args, **kwargs)

    monkeypatch.setattr(renderer, "_encoders", lambda codec: ["h264_nvenc", "libx264"])
    monkeypatch.setattr(renderer, "gpu_format", lambda path: "yuv420p")
    monkeypatch.setattr(gpu, "room", lambda vram, *, check_cancelled: True)
    monkeypatch.setattr(media, "run", simulate)
    out = render(_timeline(path), tmp_path / "out.mp4", backend="ffmpeg")
    # The failed shot is decoded again on the CPU with the same encoder, and the next shot still decodes on the GPU.
    assert attempts == [("h264_nvenc", True), ("h264_nvenc", False), ("h264_nvenc", True)]
    assert grid(out, probe(out).streams[0]) == (47, False)


@pytest.mark.parametrize(
    ("encoder", "room", "on_gpu"), [("h264_nvenc", True, True), ("h264_nvenc", False, False), ("libx264", True, False)]
)
def test_gpu_decode_only_beside_nvenc_and_when_the_gpu_has_room(tmp_path, monkeypatch, encoder, room, on_gpu):
    path = _source(tmp_path / "source.mp4", "h264", "yuv420p")
    run = media.run
    decoded = []

    def simulate(args, **kwargs):
        if "-an" in args:
            decoded.append("-hwaccel" in args)
            args = [a for a in args if a not in ("-hwaccel", "cuda")]
            if "-cq" in args:
                args[args.index("-c:v") + 1] = "libx264"
                args[args.index("-cq")] = "-crf"
                args[args.index("p2")] = "veryfast"
        return run(args, **kwargs)

    monkeypatch.setattr(renderer, "_encoders", lambda codec: [encoder])
    monkeypatch.setattr(renderer, "gpu_format", lambda path: "yuv420p")
    monkeypatch.setattr(gpu, "room", lambda vram, *, check_cancelled: room)
    monkeypatch.setattr(media, "run", simulate)
    render(_timeline(path), tmp_path / "out.mp4", backend="ffmpeg")
    assert decoded == [on_gpu, on_gpu]


def test_gpu_format_keeps_unproven_formats_on_the_cpu(tmp_path, monkeypatch):
    monkeypatch.setattr(prober, "_cuda", lambda: True)
    assert prober.gpu_format(str(_source(tmp_path / "a.mp4", "h264", "yuv420p"))) == "yuv420p"
    assert prober.gpu_format(str(_source(tmp_path / "b.mp4", "h264", "yuv420p10le"))) == ""
    assert prober.gpu_format(str(tmp_path / "missing.mp4")) == ""
    monkeypatch.setattr(prober, "_cuda", lambda: False)
    assert prober.gpu_format(str(tmp_path / "a.mp4")) == ""


def test_room_counts_memory_not_the_queue(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path))
    monkeypatch.setattr(gpu, "_memory", lambda: (8192, 6000))
    vram = media.vram_mb(2, 1)
    assert gpu.room(vram)
    # Work waiting for an encoder slot waits as long either way, so it does not move decoding to the CPU.
    waiter = gpu._hold(gpu.lease_dir() / "wait-0-000.json", {"pid": 1, "label": "ahead"})
    try:
        assert gpu.room(vram)
    finally:
        os.close(waiter)
    monkeypatch.setattr(gpu, "_memory", lambda: (8192, 1500))
    assert not gpu.room(vram)


def test_zoom_segments_check_the_full_decoder_budget_before_leasing(tmp_path, monkeypatch):
    from vedit.v2.core.ops import parse_op
    from vedit.v2.core.schema import Tracks

    path = _source(tmp_path / "source.mp4", "h264", "yuv420p")
    doc = ProjectDoc(
        canvas=Canvas(320, 180),
        sources={"c0": SourceTrack("c0", "screen", str(path), width=320, height=180, duration_s=3)},
        cuts=(CutItem("k1", "c0", "f0", "f90"),),
        tracks=Tracks(zooms=tuple(parse_op(f"zoom f{i} 2 dur=0.1s") for i in range(3, 83, 8))),
    )
    costs = []
    run = media.run

    def room(mb, *, check_cancelled):
        costs.append(mb)
        return mb <= 8192

    def simulate(args, **kwargs):
        if "-an" in args:
            assert "-hwaccel" not in args
            args[args.index("-c:v") + 1] = "libx264"
            args[args.index("-cq")] = "-crf"
            args[args.index("p2")] = "veryfast"
        return run(args, **kwargs)

    monkeypatch.setattr(renderer, "gpu_format", lambda path: "yuv420p")
    monkeypatch.setattr(gpu, "room", room)
    monkeypatch.setattr(media, "run", simulate)
    renderer._span(compile_timeline(doc, {}), tmp_path / "out.mp4", 0, 90, True, "h264_nvenc", chunk=True)
    assert costs == [10100]  # 21 inputs at 450 MB each plus 650 MB for the encoder and process.


@pytest.mark.parametrize("stage", ["capabilities", "probe", "decode", "span"])
def test_stopped_gpu_work_is_never_retried(tmp_path, monkeypatch, stage):
    path = tmp_path / "source.mp4"
    path.touch()
    attempts = []
    stopped = media.ToolStopped("cancelled")

    def stop(args, **kwargs):
        attempts.append(args)
        raise stopped

    monkeypatch.setattr(renderer, "_encoders", lambda codec: ["h264_nvenc", "libx264"])
    monkeypatch.setattr(gpu, "room", lambda vram, *, check_cancelled: True)
    monkeypatch.setattr(media, "run", stop)
    prober._cuda.cache_clear()
    if stage != "capabilities":
        monkeypatch.setattr(prober, "_cuda", lambda: True)
    if stage == "decode":
        monkeypatch.setattr(renderer, "gpu_format", lambda path: "yuv420p")
    with pytest.raises(media.ToolStopped) as caught:
        render(_timeline(path), tmp_path / "out.mp4", backend="ffmpeg", start=1 if stage == "span" else None)
    assert caught.value is stopped
    assert len(attempts) == 1
    if stage == "capabilities":
        assert "-hwaccels" in attempts[0]
    elif stage == "probe":
        assert attempts[0][0] == "ffprobe"
    elif stage == "decode":
        assert "-hwaccel" in attempts[0]


def test_gpu_decode_fixes_drop_old_nvenc_chunks_and_previews_only(monkeypatch):
    # Keys for a fixed timeline from before each GPU decode fix: unconverted frames, then CPU decoding of reported damage.
    monkeypatch.setattr(play_cache, "file_stamp", lambda path: (1, 2))
    monkeypatch.setattr(renderer, "_saved_file", lambda name: (1, 2))
    doc = ProjectDoc(
        canvas=Canvas(320, 180),
        sources={"c0": SourceTrack("c0", "screen", "a.mp4", width=320, height=180, duration_s=3, sha256="ab")},
        cuts=(CutItem("k1", "c0", "f0", "f20"),),
    )
    t = compile_timeline(doc, {})
    key = lambda encoder: renderer._chunk_key(t, t.shots[0], True, "h264", encoder)  # noqa: E731
    assert key("libx264") == "edba5efcb7ba9c3586f8e009a8fd719dd44a91af8ca5673efdc96c4279453cee"
    assert key("h264_nvenc") not in (
        "ada279b0307fa256ff7703a37d8294852220a90459fee1f93226900bc33192ca",
        "e162a85412782d3e96adfca7eed9041538e412d400da2fabc36bd65564effedc",
    )
    assert play_cache.render_key(doc) not in ("f0a9ad68ef39", "5492b285c238")


@pytest.mark.skipif(not Path("/dev/nvidia0").exists() or not prober._cuda(), reason="needs NVDEC")
def test_damage_ffmpeg_reports_is_decoded_on_the_cpu(tmp_path, monkeypatch):
    # A zeroed run, as from a bad sector. The CPU conceals the broken picture differently from NVDEC.
    clean = _source(tmp_path / "clean.mp4", "h264", "yuv420p")
    path = tmp_path / "damaged.mkv"
    media.run(["ffmpeg", "-v", "error", "-i", clean, "-c", "copy", path])
    data = bytearray(path.read_bytes())
    data[len(data) // 2 : len(data) // 2 + 8000] = bytes(8000)
    path.write_bytes(data)
    doc = ProjectDoc(
        canvas=Canvas(320, 180),
        sources={"c0": SourceTrack("c0", "screen", str(path), width=320, height=180, duration_s=3)},
        cuts=(CutItem("k1", "c0", "f0", "f90"),),
    )
    t = compile_timeline(doc, {})
    attempts = _attempts(monkeypatch, tmp_path)
    cpu, out = tmp_path / "cpu.mp4", tmp_path / "out.mp4"
    # CPU error concealment varies with frame scheduling on this damaged input.
    # Pin both CPU runs to one decoder thread so their frames are comparable.
    renderer._encode(t, cpu, 0, t.frames, True, "h264_nvenc", chunk=True, decoder_threads=1)
    renderer._span(t, out, 0, t.frames, True, "h264_nvenc", chunk=True, decoder_threads=1)
    assert [hw for hw, _ in attempts] == [False, True, False]
    # The GPU run's pictures differ, so only the retry on the CPU gives today's chunk.
    assert attempts[1][1].read_bytes() != cpu.read_bytes()
    assert out.read_bytes() == cpu.read_bytes()


@pytest.mark.parametrize("when", ["before", "waiting", "granted"])
def test_cancelled_owner_never_waits_for_gpu(tmp_path, monkeypatch, when):
    owner = media.Owner()
    attempts = []

    def blocked(*args):
        attempts.append(True)
        assert when != "before" and len(attempts) == 1, "cancelled worker still requesting GPU"
        owner.cancel()
        return when == "granted"

    monkeypatch.setattr(gpu, "lease_dir", lambda: tmp_path)
    monkeypatch.setattr(gpu, "fits", blocked)
    monkeypatch.setattr(gpu, "_memory", lambda: None)
    if when == "before":
        owner.cancel()
    monkeypatch.setattr(media.subprocess, "Popen", lambda *a, **kw: pytest.fail("started cancelled tool"))
    with owner.owns(), pytest.raises(media.ToolStopped):
        media.run(["true"], need=gpu.Need("blocked", 1))
    assert not list(tmp_path.glob("*.json"))


@pytest.mark.parametrize("stage", ["decoder_budget", "encoder_lease"])
def test_cancel_while_another_render_holds_allocator_lock(tmp_path, monkeypatch, stage):
    import fcntl
    from threading import Event, Thread

    path = tmp_path / "source.mp4"
    path.touch()
    t = _timeline(path)
    owner = media.Owner()
    waiting = Event()
    stopped = Event()
    lock = tmp_path / "alloc.lock"
    flock = fcntl.flock

    def observe(file, flags):
        if getattr(file, "name", None) == str(lock):
            waiting.set()
        return flock(file, flags)

    def work():
        with owner.owns():
            try:
                if stage == "decoder_budget":
                    renderer._span(t, tmp_path / "out.mp4", 0, 20, True, "h264_nvenc", chunk=True)
                else:
                    media.run(["true"], need=gpu.Need("preview", 1, 1))
            except media.ToolStopped:
                stopped.set()

    monkeypatch.setattr(renderer, "gpu_format", lambda path: "yuv420p")
    monkeypatch.setattr(gpu, "lease_dir", lambda: tmp_path)
    monkeypatch.setattr(gpu, "_memory", lambda: None)
    worker = Thread(target=work)
    # A suspended process retains its exclusive lock until it resumes or exits.
    with lock.open("a+") as held:
        flock(held, fcntl.LOCK_EX)
        monkeypatch.setattr(fcntl, "flock", observe)
        worker.start()
        entered = waiting.wait(3)
        owner.cancel()
        cancelled = stopped.wait(1.5)
    worker.join(3)
    assert entered and cancelled, "cancellation waited for the other render to release alloc.lock"
    assert not worker.is_alive() and not owner.pgids and not list(tmp_path.glob("*.json"))
