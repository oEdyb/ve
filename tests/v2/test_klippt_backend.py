import contextlib
import json
import socketserver
import sys
import threading
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import pytest
from msgspec.structs import replace

from vedit import media
from vedit.v2 import klippt
from vedit.v2.cli import main
from vedit.v2.core.scene import compile_scene, klippt_unsupported
from vedit.v2.core.schema import PRESETS, BackendUnavailable, Canvas, CommitInfo, CutItem, Op, Refused, SourceTrack, Tracks
from vedit.v2.core.timeline import compile_timeline
from vedit.v2.inspect import look_at, look_clip
from vedit.v2.render import render
from vedit.v2.store import save


def timeline(preset="short", camera=False, tracks=None, width=None, height=None, **kwargs):
    c = PRESETS[preset].canvas
    screen = SourceTrack(
        "c0", "screen", "/screen.mp4", duration_s=10, width=width or c.width, height=height or c.height, audio=True, group="a"
    )
    sources = {"c0": screen}
    if camera:
        sources["cam"] = replace(screen, id="cam", role="camera", path="/cam.mp4", offset_s=0.25)
    doc = replace(PRESETS[preset], sources=sources, cuts=(CutItem("k1", "c0", "2s", "4s"),), tracks=tracks or Tracks())
    return compile_timeline(replace(doc, **kwargs), {})


@pytest.mark.parametrize(
    "preset,camera,layout,fps",
    [("short", False, "no-webcam", 30), ("split", True, "vertical-stack", 30), ("youtube", True, "no-webcam", 60)],
)
def test_scene(preset, camera, layout, fps):
    tracks = Tracks(
        zooms=(Op("zoom", ("0.5s", "2", "dur=0.5s"), "z"),),
        texts=() if preset == "split" else (Op("text", ("k1", "Hi", "there"), "t"),),
        cam_modes=(Op("cam", ("k1", "fullscreen")),),
        music=(Op("music", ("0.5s", "/music.wav"), "m"),),
    )
    t = timeline(preset, camera, tracks)
    scene = compile_scene(t, True)
    assert scene["layout"]["preset"] == layout
    assert scene["layout"]["screenCover"] == (preset == "split")
    assert scene["layout"]["webcamShape"] == "rectangle"
    if preset == "split":
        assert scene["layout"]["screenRect"] == dict(x=0.0, y=0.0, width=1.0, height=0.5)
        assert scene["layout"]["webcamRect"] == dict(x=0.0, y=0.5, width=1.0, height=0.5)
    else:
        assert scene["layout"]["screenRect"] == dict(x=0.0, y=0.0, width=1.0, height=1.0)
        assert scene["annotations"][0]["text"]["content"] == "Hi there"
    assert scene["clips"] == [
        dict(
            screenPath="/screen.mp4",
            webcamPath="/cam.mp4" if camera else "",
            webcamOffsetSec=0.25 if camera else 0,
            sourceStartSec=2,
            sourceEndSec=4,
            hasAudio=True,
            muted=False,
        )
    ]
    assert scene["output"] == dict(width=960 if fps == 60 else 540, height=540 if fps == 60 else 960, fps=fps)
    assert scene["cropByClip"] == [None]
    assert scene["zoomRegions"] == [
        dict(id="z", clipIndex=0, startSec=2.5, endSec=3, scale=2, focusX=0.5, focusY=0.5, focusMode="manual", motionStyle="snappy")
    ]
    assert scene["audioOverlays"] == [
        dict(id="m", sourcePath="/music.wav", startSec=0.5, endSec=2, sourceOffsetSec=0, gain=1, fadeInSec=0, fadeOutSec=0)
    ]
    assert bool(scene["cameraFullscreenRegions"]) == camera


def test_cross_cut_source_times():
    t = timeline(
        tracks=Tracks(texts=(Op("hook", ("0.5s", "hi", "dur=1s")),)),
        cuts=(CutItem("k1", "c0", "2s", "4s", speed=2), CutItem("k2", "c0", "7s", "8s")),
    )
    scene = compile_scene(t)
    assert scene["speedRegions"] == [dict(clipIndex=0, startSec=2, endSec=4, speed=2)]
    assert [(a["clipIndex"], a["startSec"], a["endSec"]) for a in scene["annotations"]] == [(0, 3, 4), (1, 7, 7.5)]


def j_cut():
    return timeline(cuts=(CutItem("k1", "c0", "0s", "1s"), CutItem("k2", "c0", "2s", "3s", audio_lead_s=0.2)))


def test_unsupported():
    for t, reason in [
        (timeline(tracks=Tracks(overlays=(Op("place", ("k1", "/x.html")),))), "place"),
        (timeline(tracks=Tracks(audio_fx=(Op("audio-fx", ("k1", "gain=3", "dur=1s")),))), "audio-fx"),
        (j_cut(), "J/L"),
        (timeline(canvas=Canvas(fps_num=30000, fps_den=1001)), "fractional"),
        (timeline(cuts=(CutItem("k1", "c0", "0s", "1s", speed=1.35),)), "rounding"),
        (timeline(over={"layout": "pip"}), "layout"),
        # Both mean the webcam, as in FFmpeg renders and CAM_DROPPED. ve-render would enlarge the screen recording.
        *((timeline(camera=True, tracks=Tracks(cam_modes=(Op("cam", ("k1", mode)),))), "cam mode") for mode in ("camera", "full")),
        (timeline("split", True, Tracks(texts=(Op("text", ("k1", "Hi")),))), "text/hook"),
        (timeline("short", False, Tracks(texts=(Op("text", ("k1", "Hi")),)), width=1920, height=1080), "aspect"),
        (timeline(sources={"c0": SourceTrack("c0", "audio", "/a.wav", duration_s=10, audio=True)}), "audio-only"),
    ]:
        assert reason in " ".join(klippt_unsupported(t))
    sources = timeline().doc.sources
    for role in ("system", "microphone"):
        sources[role] = SourceTrack(role, role, f"/{role}.wav", group="a", audio=True, duration_s=10)
        assert "separate audio" in " ".join(klippt_unsupported(timeline(sources=sources)))


@pytest.fixture
def worker(monkeypatch):
    state = SimpleNamespace(requests=[], error=None)

    class Handler(socketserver.StreamRequestHandler):
        def handle(self):
            request = json.loads(self.rfile.readline())
            state.requests.append(request)

            def send(**fields):
                self.wfile.write(json.dumps(dict(v=1, id=request["id"], **fields)).encode() + b"\n")

            if request["op"] == "hello":
                send(ok=True, gpu="mock", features={}, encoders=[], commit="abc")
                return
            send(event="queued", position=1)
            send(event="progress", frame=1)
            if state.error == "disconnect":
                return
            if state.error:
                send(ok=False, code=state.error, error="test", retryable=False)
                return
            path = Path(request["output"]["path"])
            path.write_bytes(b"gpu")
            send(ok=True, path=str(path), frames=1)

    with TemporaryDirectory(dir="/tmp") as folder:
        sock = folder + "/worker.sock"
        monkeypatch.setenv("VE_RENDER_SOCKET", sock)
        monkeypatch.setenv("VE_RENDER_BIN", sys.executable)
        with socketserver.UnixStreamServer(sock, Handler) as server:
            thread = threading.Thread(target=server.serve_forever, args=(0.01,))
            thread.start()
            try:
                yield state
            finally:
                server.shutdown()
                thread.join()


def test_warm_worker(worker, tmp_path):
    assert klippt.Client().hello()["gpu"] == "mock"
    assert render(timeline(), tmp_path / "video.mp4", backend="klippt").read_bytes() == b"gpu"
    req = worker.requests[-1]
    assert req["output"] == dict(path=str(tmp_path / "video.mp4"), kind="video", codec="h264", profile="master")
    assert "range" not in req
    assert render(timeline(), tmp_path / "f.png", True, backend="klippt", start=12, end=13).read_bytes() == b"gpu"
    req = worker.requests[-1]
    assert req["range"] == dict(start=12, end=13)
    assert req["output"]["kind"] == "still" and req["output"]["profile"] == "proxy"


ZOOM = Tracks(zooms=(Op("zoom", ("0.5s", "2", "dur=1s"), "z"),))


@pytest.fixture
def cpu(monkeypatch):
    """Stand in for FFmpeg, whose real output test_chunk_render covers, and record what it drew."""
    drawn = []

    def chunked(t, out, root, proxy, codec, inputs, **_):
        drawn.append("proxy" if proxy else "final")
        out.write_bytes(b"cpu")
        return dict(total=len(t.shots), rendered=len(t.shots), reused=0)

    def span(t, out, start, stop, *_, **__):
        drawn.append((start, stop))
        out.write_bytes(b"cpu")

    monkeypatch.setattr("vedit.v2.render._chunked", chunked)
    monkeypatch.setattr("vedit.v2.render._span", span)
    return drawn


def test_fallback(worker, cpu, tmp_path, monkeypatch):
    out = tmp_path / "out.mp4"
    t = timeline(tracks=ZOOM)
    assert render(t, out, backend="ffmpeg").read_bytes() == b"cpu"
    assert render(replace(j_cut(), pins=t.pins), out).read_bytes() == b"cpu"
    with pytest.raises(BackendUnavailable, match="J/L"):
        render(j_cut(), out, backend="klippt")
    assert not worker.requests
    worker.error = "unsupported_feature"
    assert render(t, out).read_bytes() == b"cpu"
    assert worker.requests[-1]["op"] == "render"
    with pytest.raises(BackendUnavailable, match="unsupported_feature"):
        render(t, out, backend="klippt")
    worker.error = "missing_media"
    assert render(t, out).read_bytes() == b"cpu"
    with pytest.raises(Refused, match="missing_media"):
        render(t, out, backend="klippt")
    monkeypatch.setenv("VE_RENDER_BIN", str(tmp_path / "missing"))
    assert render(t, out).read_bytes() == b"cpu"
    with pytest.raises(BackendUnavailable, match="executable"):
        render(t, out, backend="klippt")


@pytest.mark.parametrize(
    ("t", "drawn_by"),
    [
        (timeline(), b"cpu"),
        (timeline(tracks=Tracks(texts=(Op("text", ("k1", "Hi"), "t"),))), b"cpu"),
        (timeline("split", True), b"cpu"),
        # FFmpeg would draw an empty box for this emoji, jump to this zoom and leave the webcam out of these layouts.
        (timeline(tracks=Tracks(texts=(Op("text", ("k1", "Hi \U0001f525"), "t"),))), b"gpu"),
        (timeline(tracks=Tracks(texts=(Op("text", ("k1", "DONE ✅"), "t"),))), b"gpu"),
        (timeline(tracks=Tracks(texts=(Op("text", ("k1", "24h → 3s"), "t"),))), b"gpu"),
        (timeline(tracks=ZOOM), b"gpu"),
        (timeline("split", True, Tracks(cam_modes=(Op("cam", ("k1", "fullscreen")),))), b"gpu"),
        (timeline("split", True, Tracks(cam_modes=(Op("cam", ("k1", "emphasis")),))), b"gpu"),
    ],
    ids=["cuts", "text", "split", "emoji", "checkmark", "arrow", "zoom", "fullscreen", "emphasis"],
)
def test_preview_stills_and_final_use_one_renderer(worker, cpu, tmp_path, t, drawn_by):
    assert not klippt_unsupported(t)
    outputs = [
        render(t, tmp_path / "preview.mp4", proxy=True),
        render(t, tmp_path / "final.mp4", project_dir=tmp_path),
        look_at(t, 12, tmp_path),
        look_clip(t, 0, 1, tmp_path),
    ]
    assert [out.read_bytes() for out in outputs] == [drawn_by] * 4
    assert bool(cpu) != bool(worker.requests)


def test_disconnect_and_connect_retry(worker, tmp_path, monkeypatch):
    worker.error = "disconnect"
    with pytest.raises(BackendUnavailable, match="after send"):
        render(timeline(), tmp_path / "out.mp4", backend="klippt")

    calls = []

    def retry(args, **kwargs):
        calls.append(args)
        assert args[1:3] == ["run", "--request"]
        request = json.loads(Path(args[3]).read_text())
        Path(request["output"]["path"]).write_bytes(b"retry")
        return SimpleNamespace(stdout=json.dumps(dict(v=1, id=request["id"], ok=True)).encode())

    monkeypatch.setattr(media, "run", retry)
    client = klippt.Client(tmp_path / "missing.sock", Path(sys.executable))
    reply = client.render(compile_scene(timeline()), tmp_path / "out2.mp4", kind="video", codec="h264", profile="master")
    assert reply["ok"] is True and (tmp_path / "out2.mp4").read_bytes() == b"retry" and len(calls) == 1


def test_cli_backend_exit(worker, tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["ve", "render", "--backend", "klippt"])
    save(tmp_path, replace(timeline().doc, state="edited", rev=1), CommitInfo("init", "2026-01-01T00:00:00Z"))
    assert main() == 0
    assert Path(json.loads(capsys.readouterr().out)["data"]["path"]).read_bytes() == b"gpu"
    save(tmp_path, replace(j_cut().doc, state="edited", rev=2), CommitInfo("init", "2026-01-01T00:00:00Z"))
    assert main() == 3
    assert "J/L" in json.loads(capsys.readouterr().out)["error"]
    save(tmp_path, replace(timeline().doc, state="edited", rev=3), CommitInfo("init", "2026-01-01T00:00:00Z"))
    monkeypatch.setenv("VE_RENDER_BIN", str(tmp_path / "missing"))
    assert main() == 3
    assert "VE_RENDER_BIN" in json.loads(capsys.readouterr().out)["fix"]


@pytest.mark.parametrize("offset,duration,start,end,seek", [(0, 10, 0, 2, 0), (0.25, 1, 0.25, 1.25, 0), (-0.5, 10, 0, 2, 0.5)])
def test_dialogue_gain(offset, duration, start, end, seek, worker, tmp_path):
    sources = timeline("split", True).doc.sources
    sources["dialogue"] = SourceTrack("dialogue", "dialogue", "clean.wav", offset_s=offset, duration_s=duration, audio=True)
    cut = CutItem("k1", "c0", "2s", "4s", dialogue_offset_s=2)
    tracks = Tracks(audio_fx=(Op("audio-fx", ("k1", "gain=-6dB")),))
    t = timeline("split", sources=sources, cuts=(cut,), tracks=tracks)
    render(t, tmp_path / "out.mp4", backend="klippt")
    req = worker.requests[-1]
    assert req["audio"] == dict(normalize=False, even=False)
    scene = req["scene"]
    clip = scene["clips"][0]
    assert clip["muted"] and not clip["hasAudio"] and "volume" not in clip
    assert scene["audioOverlays"] == [
        dict(
            id="dialogue-k1",
            sourcePath=str(Path("clean.wav").absolute()),
            startSec=start,
            endSec=end,
            sourceOffsetSec=seek,
            gain=pytest.approx(0.50118723),
            fadeInSec=0,
            fadeOutSec=0,
        )
    ]
    for changed in (replace(cut, speed=2), replace(cut, audio_trail_s=0.25)):
        assert klippt_unsupported(timeline(sources=sources, cuts=(changed, replace(cut, id="k2"))))
    sources["system"] = SourceTrack("system", "system", "system.wav", group="a", audio=True, duration_s=2)
    assert klippt_unsupported(timeline(sources=sources, cuts=(cut,)))


def test_clip_gain_combines_manual_and_matched_levels():
    manual = Op("audio-fx", ("k1", "gain=3"))
    matched = Op("audio-fx", ("k1", "gain=-9", "layer=match"))
    t = timeline(tracks=Tracks(audio_fx=(manual, matched)))
    assert compile_scene(t)["clips"][0]["volume"] == pytest.approx(0.50118723)


@pytest.mark.parametrize("extra", [("track=microphone", "layer=match"), ("ramp=1s",), ("to=1s",)])
def test_clip_gain_rejects_track_and_timing_options(extra):
    gain = Op("audio-fx", ("k1", "gain=-9", *extra))
    with pytest.raises(BackendUnavailable, match="audio-fx"):
        compile_scene(timeline(tracks=Tracks(audio_fx=(gain,))))


def test_clip_gain_focus(worker, tmp_path):
    from vedit.v2.core.ops import parse_op

    t = timeline(
        tracks=Tracks(
            audio_fx=(parse_op("audio-fx k1 gain=3"), parse_op("audio-fx k1 gain=3")),
            zooms=(parse_op("zoom k1 2 fx=0.72 fy=0.34"),),
        )
    )
    render(t, tmp_path / "out.mp4", backend="klippt")
    req = worker.requests[-1]
    assert req["audio"] == dict(normalize=False, even=False)
    assert req["scene"]["clips"][0]["volume"] == pytest.approx(1.99526231)
    zoom = req["scene"]["zoomRegions"][0]
    assert (zoom["focusX"], zoom["focusY"]) == (0.72, 0.34)
    for line in ("zoom k1 2 fx=nan", "zoom k1 2 fy=1.1", "zoom k1 2 fx=-1", "place k1 p depth=bad"):
        with pytest.raises(Refused):
            parse_op(line)
    for line in ("text k1 hi depth=behind", "hook hi depth=behind", "audio-fx 0s gain=1"):
        op = parse_op(line)
        assert klippt_unsupported(timeline(tracks=Tracks(**{"audio_fx" if op.name == "audio-fx" else "texts": (op,)})))


def test_follow_cursor(tmp_path, monkeypatch):
    from vedit.v2.core.ops import parse_op

    for bad in ("follow=face", "ease=bad", "follow=cursor fx=0.5", "fy=0.5 follow=cursor"):
        with pytest.raises(Refused):
            parse_op("zoom k1 2 " + bad)
    zoom = parse_op("zoom f8 1.5 dur=2s follow=cursor ease=smooth")
    t = timeline(tracks=Tracks(zooms=(zoom,)))
    region = compile_scene(t, False)["zoomRegions"][0]
    assert (region["focusMode"], region["motionStyle"]) == ("auto", "smooth")
    src = tmp_path / "screen.mp4"
    sidecar = Path(str(src) + ".cursor.json")
    sidecar.write_text(json.dumps([dict(timeMs=ms, cx=x, cy=y) for ms, x, y in [(100, 0, 0), (2400, 0.6, 0.3), (2900, 0.8, 0.5)]]))
    screen = replace(t.doc.sources["c0"], path=str(src), normalized_path=str(tmp_path / "normalized.mp4"))
    t = compile_timeline(replace(t.doc, sources={"c0": screen}), {})
    monkeypatch.setattr(klippt, "render", lambda *a, **kw: None)
    render(t, tmp_path / "clip.mp4", backend="klippt")
    assert Path(screen.media + ".cursor.json").resolve() == sidecar
    calls = []

    def capture(args, **kw):
        calls.append(args[args.index("-/filter_complex") + 1].read_text())
        args[-1].touch()

    monkeypatch.setattr(media, "run", capture)
    render(t, tmp_path / "clip.mp4", backend="ffmpeg", start=0, end=t.frames)
    assert "iw*0.7" in calls[0] and "ih*0.4" in calls[0]


@pytest.mark.parametrize(
    ("text", "lines"),
    [
        ("Line one\n", ["Line one", ""]),
        ("Line one\n\nLine three", ["Line one", "", "Line three"]),
        ("THIS TEXT GOES ON AND ON " * 4, ["THIS TEXT GOES ON AND ON"] * 4),
        ("https://example.com/hello/this/is/a/link", ["https://example.com/hello/", "this/is/a/link"]),
    ],
)
def test_zoom_preserves_wrapped_text(worker, tmp_path, text, lines):
    tracks = replace(ZOOM, texts=(Op("text", ("k1", text), "t"),))
    render(timeline("youtube", tracks=tracks), tmp_path / "out.mp4")
    annotation = worker.requests[-1]["scene"]["annotations"][0]
    assert annotation["text"]["content"].split("\n") == lines
    assert annotation["h"] >= len(lines) * 1.4 * 1920 / (18 * 1080)
    assert annotation["y"] + annotation["h"] == pytest.approx(1)


def test_checkmark_uses_the_installed_caption_font(worker, tmp_path, monkeypatch):
    from vedit.v2 import layers

    font = SimpleNamespace(getname=lambda: ("Caption Symbols", "Bold"), getlength=lambda text: 5000)
    monkeypatch.setattr(layers, "_text_font", lambda text: font)
    tracks = Tracks(texts=(Op("text", ("k1", "DONE ✅"), "t"),))
    render(timeline(tracks=tracks), tmp_path / "out.mp4")
    text = worker.requests[-1]["scene"]["annotations"][0]["text"]
    assert text["fontFamily"] == "Caption Symbols"
    assert text["content"] == "DONE ✅"


def test_cross_cut_layout_retries_font_failure_and_expires_after_render(worker, tmp_path, monkeypatch):
    from vedit.v2 import layers

    calls = []

    def font_for(text):
        calls.append(text)
        if len(calls) == 1:
            raise OSError("font temporarily unavailable")
        return SimpleNamespace(getname=lambda: (f"Family {len(calls)}", "Bold"), getlength=lambda s: len(s) * 4000)

    monkeypatch.setattr(layers, "_text_font", font_for)
    t = timeline(
        tracks=Tracks(texts=(Op("text", ("f0", "one two", "to=f90"), "t"),)),
        cuts=tuple(CutItem(f"k{i + 1}", "c0", f"{i}s", f"{i + 1}s") for i in range(3)),
    )
    for i, families in enumerate((["sans-serif", "Family 2", "Family 2"], ["Family 3"] * 3)):
        render(t, tmp_path / f"{i}.png", backend="klippt")
        annotations = worker.requests[-1]["scene"]["annotations"]
        assert [a["text"]["fontFamily"] for a in annotations] == families
        assert [a["text"]["content"] for a in annotations] == ["one two" if f == "sans-serif" else "one\ntwo" for f in families]
    assert calls == ["one two"] * 3


def test_native_caption_work_follows_output(worker, tmp_path, monkeypatch):
    laid_out = []

    def layout(text, *, layouts):
        laid_out.append(text)
        return [text], "sans-serif"

    monkeypatch.setattr("vedit.v2.render.scene_text", layout)
    tracks = replace(
        ZOOM,
        texts=tuple(Op("text", (f"f{i * 15}", word, "dur=0.5s"), word) for i, word in enumerate(("one", "two", "three", "four"))),
        audio_fx=(Op("audio-fx", ("k1", "gain=-6dB")),),
    )
    t = timeline(tracks=tracks)
    render(t, tmp_path / "frame.png", start=20)
    assert laid_out == ["two"]
    scene = worker.requests[-1]["scene"]
    assert [a["id"] for a in scene["annotations"]] == ["two"]
    assert scene["zoomRegions"] == compile_scene(t)["zoomRegions"]

    laid_out.clear()
    render(t, tmp_path / "boundary.png", start=30)
    assert laid_out == ["two", "three"]

    laid_out.clear()
    render(t, tmp_path / "sound.wav")
    scene = worker.requests[-1]["scene"]
    assert not laid_out and not scene["annotations"]
    assert scene["clips"][0]["volume"] == pytest.approx(10 ** (-6 / 20))

    render(t, tmp_path / "movie.mp4")
    assert laid_out == ["one", "two", "three", "four"]


def test_scene_matches_local_captions_without_scanning_every_shot():
    comparisons = 0

    class End(int):
        def __le__(self, other):
            nonlocal comparisons
            comparisons += 1
            return super().__le__(other)

        def __gt__(self, other):
            nonlocal comparisons
            comparisons += 1
            return super().__gt__(other)

    n = 100
    t = timeline()
    t = compile_timeline(replace(t.doc, cuts=tuple(replace(t.doc.cuts[0], id=f"k{i}") for i in range(n))), {})
    pins = tuple((Op("text", ("0s", "Title"), f"t{i}"), i * 60, End((i + 1) * 60)) for i in reversed(range(n)))
    scene = compile_scene(replace(t, pins=pins))
    assert [(a["clipIndex"], a["id"]) for a in scene["annotations"]] == [(i, f"t{i}") for i in range(n)]
    assert comparisons < n * 10


def test_cursor_links_visit_only_overlapping_shots(tmp_path, monkeypatch):
    comparisons = 0

    class Start(int):
        def __ge__(self, other):
            nonlocal comparisons
            comparisons += 1
            return super().__ge__(other)

        def __lt__(self, other):
            nonlocal comparisons
            comparisons += 1
            return super().__lt__(other)

    t = timeline()
    n = 100
    sources = {f"c{i}": replace(t.doc.sources["c0"], id=f"c{i}") for i in range(n)}
    cuts = tuple(CutItem(f"k{i}", f"c{i}", "2s", "4s") for i in range(n))
    t = compile_timeline(replace(t.doc, cuts=cuts, sources=sources), {})
    shots = tuple(replace(s, start_frame=Start(s.start_frame)) for s in t.shots)
    zoom = Op("zoom", ("0s", "2", "follow=cursor"), "z")
    pins = tuple((zoom, i * 60, i * 60 + 60) for i in reversed(range(n)))
    links = []
    monkeypatch.setattr(klippt, "link_cursor", lambda screen: links.append(screen.id))
    monkeypatch.setattr(klippt, "render", lambda *a, **kw: None)
    render(replace(t, shots=shots, pins=pins), tmp_path / "clip.mp4", backend="klippt")
    assert links == list(reversed(sources))
    assert comparisons < n * 10


def test_connect_path_too_long_retries_once(tmp_path, monkeypatch):
    calls = []

    def retry(args, **kwargs):
        request = json.loads(Path(args[3]).read_text())
        calls.append(request["id"])
        return SimpleNamespace(stdout=json.dumps(dict(v=1, id=request["id"], ok=True)).encode())

    monkeypatch.setattr(media, "run", retry)
    long_sock = tmp_path / ("deep" * 40) / "missing.sock"
    client = klippt.Client(long_sock, Path(sys.executable))
    reply = client.render(compile_scene(timeline()), tmp_path / "out.mp4", kind="video", codec="h264", profile="master")
    assert reply["ok"] and calls == [reply["id"]]

    # Top-level klippt.render must skip ensure_server on an unusable AF_UNIX path and fall back to one-shot.
    monkeypatch.setenv("VE_RENDER_BIN", sys.executable)
    monkeypatch.setenv("VE_RENDER_SOCKET", str(long_sock))
    monkeypatch.setattr(klippt, "ensure_server", lambda *_a, **_kw: pytest.fail("ensure_server called on long socket path"))
    reply2 = klippt.render(compile_scene(timeline()), tmp_path / "out2.mp4", kind="video", codec="h264", profile="master")
    assert reply2["ok"] and calls == [reply["id"], reply2["id"]]


def test_transport_error_after_connect_never_submits_twice(tmp_path, monkeypatch):
    from unittest.mock import MagicMock

    conn = MagicMock()
    conn.sendall.side_effect = ConnectionRefusedError("worker died")
    monkeypatch.setattr(klippt.socket, "socket", lambda *_: contextlib.nullcontext(conn))
    monkeypatch.setattr(media, "run", lambda *_a, **_kw: pytest.fail("duplicate render"))
    client = klippt.Client(tmp_path / "render.sock", Path(sys.executable))
    with pytest.raises(BackendUnavailable, match="after send"):
        client.render(compile_scene(timeline()), tmp_path / "out.mp4", kind="video", codec="h264", profile="master")
    conn.sendall.assert_called_once()
