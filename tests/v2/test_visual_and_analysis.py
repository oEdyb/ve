import json
import sys
from pathlib import Path

import pytest
from PIL import Image

from vedit import media
from vedit.v2.cli import main
from vedit.v2.core.ops import apply_ops, parse_op
from vedit.v2.core.schema import Canvas, CutItem, ProjectDoc, Refused, SourceTrack
from vedit.v2.core.timeline import compile_timeline
from vedit.v2.ingest import read_index
from vedit.v2.render import render
from vedit.v2.store import load
from vedit.v2.views import camera_findings


@pytest.fixture
def ve(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)

    def invoke(*args):
        monkeypatch.setattr(sys, "argv", ["ve", *args])
        status = main()
        result = json.loads(capsys.readouterr().out)
        assert not status, result
        return result

    return invoke


@pytest.fixture
def doc(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    sources = {}
    for role, color in (("screen", "black"), ("camera", "blue")):
        path = f"{role}.mkv"
        media.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", f"color={color}:s=320x180:r=30:d=2", "-c:v", "ffv1", path])
        key = "c0" if role == "screen" else "c0.camera"
        sources[key] = SourceTrack(key, role, path, width=320, height=180, duration_s=2, group="c0")
    Image.new("RGB", (320, 180), "red").save("red.png")
    return ProjectDoc(
        state="ingested",
        canvas=Canvas(320, 180),
        sources=sources,
        cuts=(CutItem("k1", "c0", "f0", "f13"), CutItem("k2", "c0", "f18", "f35")),
    )


def test_webcam(doc, tmp_path):
    for depth in ("", " depth=screen"):
        edited, _ = apply_ops(doc, [parse_op("layout k1 inset-br"), parse_op("place k1 red.png" + depth)])
        t = compile_timeline(edited, {})
        assert not any(f.code == "CAM_COVERED" for f in t.findings)
        assert bool(camera_findings(t, tmp_path)) == (not depth)
        im = Image.open(render(t, tmp_path / f"{bool(depth)}.png", start=4, end=5, backend="ffmpeg")).convert("RGB")
        assert im.getpixel((20, 20))[0] > 220
        assert im.getpixel((270, 150))[2 if depth else 0] > 220
        if not depth:
            accepted, _ = apply_ops(edited, [parse_op("accept CAM_COVERED ov1")])
            assert not camera_findings(compile_timeline(accepted, {}), tmp_path)
    with pytest.raises(Refused, match="requires a video"):
        compile_timeline(apply_ops(doc, [parse_op("place k1 red.png cue=500ms")])[0], {})


@pytest.mark.parametrize(
    "op", ["text k1 hi depth=screen", "hook k1 hi cue=1s", "text k1 hi cue=1s", "place k1 file cue=-1s", "place k1 file cue=nans"]
)
def test_invalid_options(op):
    with pytest.raises(Refused):
        parse_op(op)


@pytest.mark.parametrize("depth", ["screen", "front"])
def test_plate_phase(doc, tmp_path, depth):
    media.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "nullsrc=s=320x180:r=15:d=2,geq=lum='20+7*N':cb=128:cr=128",
            "-c:v",
            "ffv1",
            "plate.mkv",
        ]
    )
    t = compile_timeline(apply_ops(doc, [parse_op(f"place f2 plate.mkv to=f28 depth={depth} cue=1s")])[0], {})

    def levels(name, **kwargs):
        path = render(t, tmp_path / name, backend="ffmpeg", **kwargs)
        return list(media.run(["ffmpeg", "-v", "error", "-i", path, "-vf", "scale=1:1,format=gray", "-f", "rawvideo", "-"]).stdout)

    direct = levels("direct.mp4", start=0, end=30)
    assert len(direct) == 30
    assert max(direct[:2] + direct[28:]) < 5
    # Decode the native plate separately with FFmpeg's RGBA/YUVA range conversions.
    # No timing filters: 1s is native frame 15, held for two program frames.
    reference = media.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-i",
            "plate.mkv",
            "-vf",
            "format=rgba,scale=320:-2,format=yuva420p,format=yuv420p,scale=1:1,format=gray",
            "-f",
            "rawvideo",
            "-",
        ]
    ).stdout
    expected = [reference[15 + n // 2] for n in range(26)]
    assert direct[2:28] == pytest.approx(expected, abs=3)
    assert levels("full.mp4", project_dir=tmp_path) == pytest.approx(direct, abs=2)
    assert levels("partial.mp4", start=13, end=25) == pytest.approx(direct[13:25], abs=2)


@pytest.mark.parametrize(("voice", "room", "excited"), [(7, 0, False), (0, 9, False), (0, 0, True)])
def test_acoustic(ve, voice, room, excited, monkeypatch):
    for i in range(2):
        speech = 0.1 * 10 ** (i * voice / 20)
        quiet = 0.001 * 10 ** (i * room / 20)
        peak = 2.75 if excited and i else 1
        signal = f"aevalsrc='sin(2*PI*400*t)*if(lt(mod(t,1),0.6),{speech}*if(lt(t,0.2),{peak},1),{quiet})':s=48000:d=3"
        media.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-f",
                "lavfi",
                "-i",
                "color=black:s=160x90:r=30:d=3",
                "-f",
                "lavfi",
                "-i",
                signal,
                "-c:v",
                "ffv1",
                "-c:a",
                "pcm_s16le",
                f"{i}.mkv",
            ]
        )
    ve("init", "0.mkv", "1.mkv", "--preset", "short")
    assert ve("show", "joins", "j1")["data"]["joins"][0]["acoustic"] == "not_run"
    result = ve("show", "joins", "--analyze", "--full")
    info = result["data"]["joins"][0]["acoustic"]
    assert info["voice_step_db"] == pytest.approx(voice, abs=0.2)
    assert info["room_step_db"] == pytest.approx(room, abs=0.2)
    assert any(f["code"] == "SOUND_JUMP" for f in result["findings"]) == bool(voice)
    if voice:
        assert info["repair"] == "audio-fx k2 gain=-7dB track=microphone"

    if room:
        assert not info["repair"]

    def forbidden(*args, **kwargs):
        pytest.fail("decoded again")

    monkeypatch.setattr(media, "run", forbidden)

    def stamps():
        return {p: p.stat().st_mtime_ns for p in Path(".ve/cache").glob("join-*.json")}

    before = stamps()
    ve("do", "text k1 Hi")
    assert ve("show", "joins", "j1")["data"]["joins"][0]["acoustic"] == info
    check = ve("check", "--audio")["data"]
    assert check["audio_analyzed"] and check["analyzed_joins"] == 1 and check["sound_jumps"] == int(bool(voice))
    assert before == stamps() and len(before) == 1
    if voice:
        ve("do", info["repair"])
        assert ve("show", "joins", "j1", "--analyze")["data"]["joins"][0]["acoustic"]["voice_step_db"] == pytest.approx(0, abs=0.2)
        ve("do", "audio-fx k2 gain=8dB track=microphone")
        updated = ve("show", "joins", "j1", "--analyze")["data"]["joins"][0]["acoustic"]
        assert updated["repair"] == "audio-fx k2 gain=-7dB track=microphone"

        # The automatic layer cancels the 7 dB source difference. Only the manual dip needs repair.
        ve("do", "remove afx1", "audio-fx k2 gain=-7dB track=microphone layer=match", "audio-fx k2 gain=-10dB track=microphone")
        dip = ve("show", "joins", "j1", "--analyze")["data"]["joins"][0]["acoustic"]
        assert dip["voice_step_db"] == pytest.approx(-10, abs=0.2)
        ve("do", dip["repair"])
        fixed = ve("show", "joins", "j1", "--analyze")["data"]["joins"][0]["acoustic"]
        assert fixed["voice_step_db"] == pytest.approx(0, abs=0.2)
        assert not fixed["repair"]


def test_analyzer(project, ve):
    result = ve("run", "analyze", "max_frames=2")["data"]
    index_path = load(project).sources["c0"].index_path
    assert index_path is not None
    manifest = Path(index_path)
    assert manifest.parent == project / ".ve/cache" and manifest.name.startswith("index-c0-") and manifest.suffix == ".json"
    assert read_index(manifest).v == 1 and ve("show", "index")["data"]["total"]
    frame = Path(result["frames"][0])
    assert frame.stem.startswith("c0@") and len(result["frames"]) <= 2
    im = Image.open(frame).convert("L")
    assert im.crop((7, 7, 150, 38)).getextrema() == (0, 255)
    ve("do", "edge k1 end c0@1s")
    Path("events.json").write_text(json.dumps({"events": [{"kind": "subtitle", "start": 5, "end": 12, "text": "IS IT MORNING?"}]}))
    ve("run", "analyze", "source=c0", "from_json=events.json", "frames=false")
    hit = ve("show", "index", "--unused", "--kind", "subtitle")["data"]["events"][0]
    assert hit["text"] == "IS IT MORNING?" and hit["end"] == 10
    updated_index_path = load(project).sources["c0"].index_path
    assert updated_index_path is not None and updated_index_path != index_path
    assert len(read_index(Path(updated_index_path)).events) > 1


def test_private(project, ve, monkeypatch):
    ve("do", "section private k1 raw=c0@1s-5s:camera,microphone")
    monkeypatch.setattr(media, "run", lambda *a, **kw: pytest.fail("decoded redacted screen"))
    assert not ve("run", "analyze", "section=private")["data"]["frames"]
    assert not (project / ".ve/analyze").exists()


def test_chunk_identity(doc):
    from vedit.v2.render import _chunk_key

    keys = set()
    for opts in ("depth=front", "depth=screen", "depth=screen cue=500ms"):
        edited, _ = apply_ops(doc, [parse_op(f"place k1 camera.mkv {opts}")])
        t = compile_timeline(edited, {})
        keys.add(_chunk_key(t, t.shots[0], False, "h264", "libx264"))
    assert len(keys) == 3


def test_displaced_join_and_boundary_evidence(tmp_path, monkeypatch):
    import numpy as np
    from msgspec.structs import replace

    from vedit.v2 import audio_analysis
    from vedit.v2.core.ops import WordTiming

    sources = {}
    for i in range(2):
        key = f"c{i}"
        for role in ("screen", "system", "microphone"):
            name = key if role == "screen" else f"{key}.{role}"
            path = tmp_path / name
            path.touch()
            sources[name] = SourceTrack(name, role, str(path), duration_s=2, group=key, audio=role != "screen")
    cuts = (CutItem("k1", "c0", "0s", "2s"), CutItem("k2", "c1", "0s", "2s"))
    base = ProjectDoc(state="ingested", cuts=cuts, sources=sources)
    words = {"c1": [WordTiming(0.5, 0.8, "Speech")]}

    def levels(src, *args):
        data = np.full(200, -40 if src.role == "system" else -60, dtype=np.float32)
        if src.id == "c1.microphone":
            data[30:35] = -32
        return data

    monkeypatch.setattr(audio_analysis, "envelope", levels)
    records, findings = audio_analysis.analyze(compile_timeline(base, words), words, tmp_path, True)
    assert not findings and records["j1"].pre_onset_db == 28 and records["j1"].system_cut_db == -40
    moved = replace(base, cuts=(CutItem("k3", "c0", "0s", "1s"), *cuts))
    cached, _ = audio_analysis.analyze(compile_timeline(moved, words), words, tmp_path, False)
    assert cached == {"j2": records["j1"]}
    muted, _ = apply_ops(base, [parse_op("mute k2 track=microphone")])
    after, _ = audio_analysis.analyze(compile_timeline(muted, words), words, tmp_path, True)
    assert after["j1"].pre_onset_db is None and after["j1"].room_step_db is None


def test_overlapping_privacy(project, ve):
    ve("do", "section open k1 raw=c0@1s-4s", "section private k1 raw=c0@2s-3s:camera,microphone")
    result = ve("run", "analyze", "section=open")["data"]
    assert result["frames"]
    index_path = load(project).sources["c0"].index_path
    assert index_path is not None
    for e in read_index(Path(index_path)).events:
        assert 1 <= e.start < e.end <= 2 or 3 <= e.start < e.end <= 4


def test_alpha_boundary(doc, tmp_path, ve):
    from vedit.v2.core.schema import CommitInfo
    from vedit.v2.store import save

    save(tmp_path, doc, CommitInfo("init", "2026-01-01T00:00:00Z"))
    ve("do", "layout k1 inset-br", "place k1 overlay.png")
    # At 320x180 the inset is 80x44, with a six-pixel margin.
    for width in (39, 40):
        image = Image.new("RGBA", (320, 180))
        image.paste("red", (234, 130, 234 + width, 174))
        image.save("overlay.png")
        for result in (ve("show", "findings")["data"], ve("check")):
            assert any(f["code"] == "CAM_COVERED" for f in result["findings"]) == (width == 40)


def test_manifest_preserved_privacy(project, ve):
    Path("old.json").write_text(json.dumps([dict(start=i, end=i + 0.2, kind="subtitle") for i in (0, 1, 2, 4)]))
    ve("run", "analyze", "from_json=old.json", "frames=false")
    ve("do", "section open k1 raw=c0@1s-4s", "section hidden k1 raw=c0@2s-3s:camera")
    ve("run", "analyze", "section=open", "frames=false")
    index_path = load(project).sources["c0"].index_path
    assert index_path is not None
    events = read_index(Path(index_path)).events
    assert [e.start for e in events if e.kind == "subtitle"] == [1]


def test_preserve_analysis_events_by_kind_and_strict_overlap():
    from vedit.v2.core.index import IndexEvent
    from vedit.v2.tools.builtin.analyze import preserved_events

    left = IndexEvent(0, 1, "scene")
    right = IndexEvent(6, 7, "scene")
    motion = IndexEvent(2, 3, "motion")
    old = (left, IndexEvent(4, 5, "scene"), motion, right, IndexEvent(7, 9, "scene"))
    fresh = [IndexEvent(2, 3, "scene"), IndexEvent(1, 6, "scene")]
    assert preserved_events(old, fresh, [(0, 8)]) == [left, motion, right]
    assert preserved_events(old, [], [(0, 8)]) == list(old[:-1])


def test_analysis_refresh_does_not_compare_every_pair():
    from vedit.v2.core.index import IndexEvent
    from vedit.v2.tools.builtin.analyze import preserved_events

    comparisons = 0

    class Start(float):
        def __lt__(self, other):
            nonlocal comparisons
            comparisons += 1
            return super().__lt__(other)

    # Every old event falls in a gap. A linear search per event takes n² comparisons.
    n = 512
    old = tuple(IndexEvent(i + 0.25, i + 1, "scene") for i in range(n))
    fresh = [IndexEvent(Start(i), i + 0.25, "scene") for i in reversed(range(n))]
    assert preserved_events(old, fresh, [(0, n)]) == list(old)
    assert comparisons < 4 * n * n.bit_length()


def test_import_checks_overlapping_roles_without_rescanning_every_span(tmp_path):
    import msgspec

    from vedit.v2.core.index import IndexEvent
    from vedit.v2.core.schema import ReviewSpan, Section
    from vedit.v2.tools.builtin.analyze import run
    from vedit.v2.tools.registry import ToolCtx

    comparisons = 0

    class End(float):
        def __gt__(self, other):
            nonlocal comparisons
            comparisons += 1
            return super().__gt__(other)

    n = 512
    src = SourceTrack("c0", "screen", "unused", sha256="abc", width=640, height=360, duration_s=n)
    both = ("screen", "microphone")
    spans = tuple(ReviewSpan("c0", i, End(i + 0.5), ("screen",)) for i in reversed(range(n)))
    section = Section("open", sources=(*spans, ReviewSpan("c0", 0, n, both)))
    doc = ProjectDoc(sources={"c0": src}, sections=(section,))
    ctx = ToolCtx(tmp_path, False, doc, compile_timeline(doc, {}))
    # Touching either edge is safe. Crossing into a screen-only span blocks mixed evidence.
    safe = [IndexEvent(i + 0.5, i + 1, "motion", roles=both) for i in range(n)]
    blocked = IndexEvent(0.75, 1.25, "motion", roles=both)
    screen = IndexEvent(0, 1, "scene", roles=("screen",))
    (tmp_path / "events").write_bytes(msgspec.json.encode([blocked, *reversed(safe), screen]))
    result = run(ctx, {"from_json": "events", "frames": "false"})
    assert read_index(Path(result.artifacts["c0"])).events == (screen, *safe)
    assert comparisons < 4 * n * n.bit_length()


@pytest.mark.parametrize(("start", "end"), [(1, 1), (1.5, 0.5)])
def test_import_respects_degenerate_saved_restrictions(tmp_path, start, end):
    import msgspec

    from vedit.v2.core.index import IndexEvent
    from vedit.v2.core.schema import ReviewSpan, Section
    from vedit.v2.tools.builtin.analyze import run
    from vedit.v2.tools.registry import ToolCtx

    src = SourceTrack("c0", "screen", "unused", sha256="abc", width=640, height=360, duration_s=2)
    span = ReviewSpan("c0", start, end, ("screen",))
    doc = ProjectDoc(sources={"c0": src}, sections=(Section("open", sources=(span,)),))
    ctx = ToolCtx(tmp_path, False, doc, compile_timeline(doc, {}))
    both = ("screen", "microphone")
    # Both strict comparisons must hold, even when the saved endpoints are reversed.
    blocked = IndexEvent(0, 2, "motion", roles=both)
    left = IndexEvent(0, start, "motion", roles=both)
    right = IndexEvent(end, 2, "motion", roles=both)
    (tmp_path / "events").write_bytes(msgspec.json.encode([blocked, left, right]))
    result = run(ctx, {"from_json": "events", "frames": "false"})
    assert read_index(Path(result.artifacts["c0"])).events == (left, right)


requires_motion_cache = pytest.mark.skipif(not Path("/proc/self/fd").is_dir(), reason="Motion caching needs /proc/self/fd")


def test_motion_without_proc_decodes_the_original_path_each_time(project, ve, monkeypatch):
    is_dir = Path.is_dir
    monkeypatch.setattr(Path, "is_dir", lambda path: path != Path("/proc/self/fd") and is_dir(path))
    decode = media.run
    inputs = []

    def track(args, **kwargs):
        if "rawvideo" in args:
            inputs.append((args[args.index("-i") + 1], kwargs.get("pass_fds", ())))
        return decode(args, **kwargs)

    monkeypatch.setattr(media, "run", track)
    source = load(project).sources["c0"].media
    first = ve("run", "analyze", "frames=false")["data"]["artifacts"]
    assert read_index(Path(first["c0"])).events
    assert ve("run", "analyze", "frames=false")["data"]["artifacts"] == first
    assert inputs == [(source, ()), (source, ())]
    assert not list(project.glob(".ve/cache/motion-*.json"))


@requires_motion_cache
def test_motion_reuse_requires_the_same_permitted_window(project, ve, monkeypatch):
    decode = media.run
    windows = []

    def track(args, **kwargs):
        if "rawvideo" in args:
            windows.append((float(args[args.index("-ss") + 1]), float(args[args.index("-t") + 1])))
        return decode(args, **kwargs)

    monkeypatch.setattr(media, "run", track)
    first = ve("run", "analyze", "frames=false")["data"]["artifacts"]
    assert ve("run", "analyze", "frames=false")["data"]["artifacts"] == first
    assert windows == [(0, 10)]
    ve("do", "section hidden k1 raw=c0@2s-3s:camera")
    restricted = ve("run", "analyze", "frames=false")["data"]["artifacts"]
    assert windows == [(0, 10), (0, 2), (3, 7)]
    ve("do", "remove section:hidden")
    expanded = ve("run", "analyze", "frames=false")["data"]["artifacts"]
    # Fresh full-window events return alongside nonoverlapping prior events.
    restored = set(read_index(Path(expanded["c0"])).events)
    assert set(read_index(Path(first["c0"])).events) <= restored
    assert any(e.start == 3 and e.kind == "scene" for e in restored)
    assert all(e.end <= 2 or e.start >= 3 for e in read_index(Path(restricted["c0"])).events)
    assert windows == [(0, 10), (0, 2), (3, 7)]


@requires_motion_cache
def test_cached_motion_reclassifies_speech_and_repairs_bad_scores(project, monkeypatch):
    from types import SimpleNamespace

    from vedit.v2.core.index import overlap_index
    from vedit.v2.core.ops import WordTiming
    from vedit.v2.tools.builtin.analyze import candidates

    src = load(project).sources["c0"]
    decode = media.run
    calls = []

    def track(args, **kwargs):
        if "rawvideo" not in args:
            return decode(args, **kwargs)
        calls.append(args)
        # Two solid frames differing by ten gray levels, below the scene threshold.
        return SimpleNamespace(stdout=bytes(64 * 36) + bytes([10]) * (64 * 36))

    monkeypatch.setattr(media, "run", track)

    def motion(words):
        speech = overlap_index([(w.start_s, w.end_s) for w in words])
        (_, scene), (score, event) = candidates(project, src, 0, 0.5, speech, None, 0)
        assert scene.kind == "scene" and score == 10 and event.start == 0.25
        return event.kind

    assert motion([WordTiming(0, 0.25)]) == "silent_motion"
    assert motion([WordTiming(0.25, 0.5)]) == "motion"
    assert len(calls) == 1
    cached = next(project.glob(".ve/cache/motion-*.json"))
    digest, scores = json.loads(cached.read_bytes())
    cached.write_text(json.dumps(["0" * len(digest), scores], separators=(",", ":")))
    assert motion([WordTiming(0, 0.25)]) == "silent_motion"
    assert motion([WordTiming(0.25, 0.5)]) == "motion"
    assert len(calls) == 2


def test_motion_does_not_cache_a_temporary_symlink_target(tmp_path, monkeypatch):
    from vedit.v2.tools.builtin.analyze import candidates

    first, other = tmp_path / "still.mp4", tmp_path / "moving.mp4"
    for path, pattern in [(first, "color=black:"), (other, "testsrc2=")]:
        media.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", f"{pattern}s=160x90:r=30:d=2", "-c:v", "libx264", path])
    link = tmp_path / "screen.mp4"
    link.symlink_to(first)
    src = SourceTrack("c0", "screen", str(link))
    decode = media.run

    def swap(args, **kwargs):
        if "rawvideo" not in args:
            return decode(args, **kwargs)
        link.unlink()
        link.symlink_to(other)
        try:
            return decode(args, **kwargs)
        finally:
            link.unlink()
            link.symlink_to(first)

    with monkeypatch.context() as patch:
        patch.setattr(media, "run", swap)
        candidates(tmp_path, src, 0, 2, None, None, 0)
    assert [score for score, _ in candidates(tmp_path, src, 0, 2, None, None, 0)] == [0]
    other.replace(first)
    assert len(candidates(tmp_path, src, 0, 2, None, None, 0)) > 1


@requires_motion_cache
def test_motion_preserves_fractional_scores_and_rejects_bad_payloads(tmp_path, monkeypatch):
    import base64
    import hashlib
    import struct
    from types import SimpleNamespace

    from vedit.v2.tools.builtin.analyze import _scores

    recording = tmp_path / "short.mp4"
    recording.write_bytes(b"\0\0\0\x10ftypisom0000")
    decode = media.run
    calls = []

    def track(args, **kwargs):
        if "rawvideo" not in args:
            return decode(args, **kwargs)
        calls.append(args)
        return SimpleNamespace(stdout=bytes(64 * 36 * 2 - 1) + b"\x01")

    monkeypatch.setattr(media, "run", track)

    def check():
        assert _scores(tmp_path, str(recording), 0, 10).tolist() == [1 / (64 * 36)]

    check()
    check()
    assert len(calls) == 1
    cached = next(tmp_path.glob(".ve/cache/motion-*.json"))
    for count, value in [(1, float("nan")), (1, float("inf")), (1, -1), (1, 256), (2, 1)]:
        raw = struct.pack("<Qd", count, value)
        digest = hashlib.sha256(cached.stem.encode() + raw).hexdigest()
        payload = json.dumps([digest, base64.b64encode(raw).decode()], separators=(",", ":"))
        assert len(payload) == cached.stat().st_size
        cached.write_text(payload)
        before = len(calls)
        check()
        check()
        assert len(calls) == before + 1


@requires_motion_cache
def test_motion_probe_does_not_block_when_a_fifo_replaces_the_recording(tmp_path, monkeypatch):
    import errno
    import os
    from types import SimpleNamespace

    from vedit.v2.tools.builtin.analyze import _scores

    source = tmp_path / "screen.mp4"
    source.write_bytes(b"\0\0\0\x10ftypisom0000")
    original_open = os.open
    opened = []

    def swap(path, flags, *args, **kwargs):
        if Path(path) != source:
            return original_open(path, flags, *args, **kwargs)
        # Never attempt a blocking open on the real FIFO, even on regression.
        assert flags & os.O_NONBLOCK
        source.unlink()
        os.mkfifo(source)
        fd = original_open(path, flags, *args, **kwargs)
        opened.append(fd)
        return fd

    def decode(args, **kwargs):
        assert len(opened) == 1
        with pytest.raises(OSError) as exc:
            os.fstat(opened[0])
        assert exc.value.errno == errno.EBADF
        assert args[args.index("-i") + 1] == str(source) and not kwargs.get("pass_fds")
        return SimpleNamespace(stdout=bytes(64 * 36) + bytes([10]) * (64 * 36))

    def reject_read(fd, size):
        pytest.fail("The probe must reject the FIFO before reading it")

    monkeypatch.setattr(os, "read", reject_read)
    monkeypatch.setattr(os, "open", swap)
    monkeypatch.setattr(media, "run", decode)
    assert _scores(tmp_path, str(source), 0, 0.5).tolist() == [10]
    assert not list(tmp_path.glob(".ve/cache/motion-*.json"))


def test_motion_checks_unsorted_speech_once_per_recording(tmp_path, monkeypatch):
    from types import SimpleNamespace

    import numpy as np

    from vedit.v2.core.ops import WordTiming
    from vedit.v2.tools.builtin import analyze
    from vedit.v2.tools.registry import ToolCtx

    scans = 0

    class Words(list):
        def __iter__(self):
            nonlocal scans
            scans += 1
            return super().__iter__()

    # The long word covers three tiles despite a nested word. A point inside
    # a tile counts, but a point exactly on a boundary touches neither side.
    words = Words([WordTiming(1.625, 1.625), WordTiming(1.25, 1.25), WordTiming(0.5, 0.6), WordTiming(0.25, 1)])
    src = SourceTrack("c0", "screen", "unused", sha256="abc", width=640, height=360, duration_s=4)
    doc = ProjectDoc(sources={"c0": src})
    services = SimpleNamespace(words=lambda: {"c0": words})
    ctx = ToolCtx(tmp_path, False, doc, compile_timeline(doc, {}), services)
    monkeypatch.setattr(analyze, "windows", lambda *_: [(0, 2), (3, 4)])
    monkeypatch.setattr(analyze, "_scores", lambda _, __, a, b: np.full(int((b - a) * 4) - 1, 10.0))
    result = analyze.run(ctx, {"frames": "false"})
    events = read_index(Path(result.artifacts["c0"])).events
    assert [(e.start, e.kind) for e in events] == [
        (0, "scene"),
        (0.25, "motion"),
        (0.5, "motion"),
        (0.75, "motion"),
        (1, "silent_motion"),
        (1.25, "silent_motion"),
        (1.5, "motion"),
        (1.75, "silent_motion"),
        (3, "scene"),
        (3.25, "silent_motion"),
        (3.5, "silent_motion"),
        (3.75, "silent_motion"),
    ]
    assert scans <= 1


def test_unusable_word_times_still_suppress_audio_analysis(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import Mock

    import numpy as np

    from vedit.v2.core.ops import WordTiming
    from vedit.v2.tools.builtin import analyze
    from vedit.v2.tools.registry import ToolCtx

    src = SourceTrack("c0", "screen", "unused", sha256="abc", width=640, height=360, duration_s=0.5, audio=True)
    doc = ProjectDoc(sources={"c0": src})
    services = SimpleNamespace(words=lambda: {"c0": [WordTiming(float("nan"), float("nan"))]})
    ctx = ToolCtx(tmp_path, False, doc, compile_timeline(doc, {}), services)
    quiet_track = Mock(return_value=(None, 0.0))
    monkeypatch.setattr(analyze, "quiet_track", quiet_track)
    monkeypatch.setattr(analyze, "_scores", lambda *_: np.array([10.0]))
    result = analyze.run(ctx, {"frames": "false"})
    events = read_index(Path(result.artifacts["c0"])).events
    assert [event.kind for event in events] == ["scene", "silent_motion"]
    quiet_track.assert_not_called()


def test_acoustic_checks_restored_microphone_after_clean_dialogue(ve):
    # A restored section of the same take follows the picture exactly, but the
    # raw microphone has twice the speech amplitude of the cleaned dialogue.
    for name, gain in (("mic.wav", 0.2), ("clean.wav", 0.1)):
        signal = f"aevalsrc='sin(2*PI*400*t)*if(lt(mod(t,1),0.6),{gain},0.001)':s=48000:d=6"
        media.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", signal, name])
    media.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=s=160x90:r=30:d=6", "-c:v", "ffv1", "screen.mkv"])
    handoff = dict(
        kind="klippt-source-handoff",
        version=4,
        sources=[dict(assetId="x", screen=dict(file="screen.mkv"), microphone=dict(file="mic.wav"))],
        edit=dict(clean=dict(pieces=[dict(assetId="x", sourceStartSec=0, sourceEndSec=3)])),
        cleanDialogue=dict(file="clean.wav"),
    )
    Path("handoff.json").write_text(json.dumps(handoff))
    ve("init", "handoff.json", "--clean")
    ve("do", "keep c0@3s c0@6s")
    result = ve("show", "joins", "--analyze", "--full")
    assert any(f["code"] == "SOUND_JUMP" for f in result["findings"])
    info = result["data"]["joins"][0]["acoustic"]
    assert info["voice_step_db"] == pytest.approx(6.02, abs=0.1)
    ve("do", info["repair"])
    fixed = ve("show", "joins", "--analyze", "--full")
    assert fixed["data"]["joins"][0]["acoustic"]["voice_step_db"] == pytest.approx(0, abs=0.1)
