import json
import sys
import wave
from pathlib import Path

import pytest
from PIL import Image

from vedit import media
from vedit.v2.cli import main
from vedit.v2.core.schema import CommitInfo
from vedit.v2.probe import grid, probe
from vedit.v2.store import load


@pytest.fixture
def cli(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)

    def invoke(*args, code=0):
        monkeypatch.setattr(sys, "argv", ["ve", *map(str, args)])
        status = main()
        output = json.loads(capsys.readouterr().out)
        assert status == code, output
        assert output["ok"] == (code == 0)
        return output.get("data", output)

    return invoke


def video(path, volume=1, vfr=False):
    media.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=s=160x90:r=30:d=2",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:duration=2",
            "-af",
            f"volume={volume}",
            "-vf",
            "select=not(eq(mod(n\\,5)\\,1))" if vfr else "null",
            "-fps_mode",
            "vfr",
            "-c:v",
            "libx264",
            path,
        ]
    )
    return path


def test_inspect(cli, tmp_path):
    cli("init", video("a.mp4"), video("b.mp4", 0.5), "--preset", "short")
    assert not load(tmp_path).sources["c0"].vfr_normalized
    cli("do", "drop k1", "--dry")
    assert load(tmp_path).rev == 1
    cli("do", "drop k1", "--rev", 0, code=2)
    cli("do", "edge k1 end c0@1s", "version alt")
    cli("do", "drop k2", "--alt", "alt")
    assert cli("show", "--alt", "alt")["frames"] == 30
    assert cli("show")["frames"] == 90
    cli("undo")
    cli("undo")
    assert load(tmp_path).rev == 5 and len(load(tmp_path).cuts) == 2 and not load(tmp_path).versions
    for mode, target in [("at", "f0"), ("strip", "k2"), ("span", "0s-4s"), ("clip", "1s-3s"), ("wave", "0s-4s")]:
        out = Path(cli("look", mode, target)["path"])
        assert out.stat().st_size > 100
        if mode != "clip":
            with Image.open(out) as im:
                if mode == "strip":
                    assert im.width == 1760
                if mode == "span":
                    assert im.width == 960
                im.verify()
    result = cli("listen", "joins")
    assert result["joins"][0]["at_s"] == 2
    with wave.open(result["reel"]) as f:
        assert f.getnframes() == 72000
    assert cli("listen", "at", "0s-1s")["peak_dbfs"] < 0
    folder = tmp_path / ".ve/tools"
    folder.mkdir()
    (folder / "demo_tool.py").write_text('from vedit.v2.tools.registry import ToolSpec\nTOOL=ToolSpec("demo","test",{},lambda ctx,p:42)')
    assert "demo" not in {t["name"] for t in cli("tools")["tools"]}
    assert {t["name"] for t in cli("tools", "--trust-project-tools")["tools"]} >= {"demo", "html", "cutout", "match-voice", "sfx"}
    assert cli("run", "demo", "--trust-project-tools")["result"] == 42
    assert cli("run", "match-voice", "--dry")["clips"]["k2"]["gain_db"] == pytest.approx(6.02, abs=0.15)
    assert not load(tmp_path).tracks.audio_fx
    cli("run", "match-voice")
    assert len(load(tmp_path).tracks.audio_fx) == 2
    cli("do", "audio-fx 0s gain=3 dur=1s")
    cli("render", "--backend", "klippt", code=3)
    cli("undo")
    before = load(tmp_path)
    path = Path(cli("render", "--proxy")["path"])
    assert grid(path, probe(path).streams[0]) == (120, False)
    assert load(tmp_path) == before
    cli("check", "--final", code=4)
    final_path = Path(cli("render", "--final")["path"])
    assert grid(final_path, probe(final_path).streams[0]) == (120, False)
    assert cli("check", "--final")["frames"] == 120
    assert json.loads(Path(cli("export", "otio")["path"]).read_text())["OTIO_SCHEMA"] == "Timeline.1"


def test_vfr(cli, tmp_path):
    cli("init", video("a.mp4", vfr=True))
    src = load(tmp_path).sources["c0"]
    assert src.vfr_normalized and src.path != src.media
    path = Path(src.media)
    assert grid(path, probe(path).streams[0]) == (60, False)


def test_handoff(cli, tmp_path):
    video("a.mp4")
    piece = dict(assetId="x", sourceStartSec=0, sourceEndSec=2)
    tr = dict(
        assetId="x",
        engine="cohere",
        model="transcribe",
        verbatim=True,
        provenance={"offsetSec": 0.2},
        words=[dict(text="hello", startSec=0.5, endSec=0.9)],
    )
    h = dict(
        kind="klippt-source-handoff",
        version=4,
        sources=[
            dict(
                assetId="x",
                screen=dict(file="a.mp4", audio=[dict(role="microphone", file="a.mp4", offsetSec=0.2)]),
                camera=dict(file="a.mp4", offsetSec=-0.1),
            )
        ],
        edit=dict(full=dict(pieces=[piece]), clean=dict(pieces=[{**piece, "sourceEndSec": 1}])),
        transcript=dict(transcripts=[tr]),
    )
    Path("handoff.json").write_text(json.dumps(h))
    cli("init", "handoff.json", "--clean", code=2)
    tr["provenance"]["clock"] = "screen"
    Path("handoff.json").write_text(json.dumps(h))
    cli("init", "handoff.json", "--clean")
    assert cli("show", "words")["words"][0]["at_s"] == 0.5
    assert cli("show")["frames"] == 30
    src = load(tmp_path).sources
    assert src["c0.microphone"].offset_s == 0.2
    assert src["c0.camera"].offset_s == -0.1
    assert json.loads(Path(src["c0"].words_path).read_text())["transcripts"] == [tr]
    tracks = json.loads(Path(cli("export", "otio")["path"]).read_text())["tracks"]["children"]
    assert tracks[2]["children"][0]["source_range"]["duration"]["value"] == 6
    assert tracks[1]["children"][0]["source_range"]["start_time"]["value"] == 3


def test_layers_and_errors(cli, tmp_path):
    cli("init", video("src.mp4"))
    cli("do", "text 0s 'A test'", "zoom 1s 1.5", "sfx 0s src.mp4")
    before = load(tmp_path)
    path = Path(cli("render", "--proxy")["path"])
    assert grid(path, probe(path).streams[0]) == (60, False)
    assert load(tmp_path) == before
    cli("do", "drop k1")
    cli("check", "--final", code=4)
    cli("undo")
    Path("plate.html").write_text("<p>Test</p>")
    cli("run", "html", "target=0s", "file=plate.html")
    assert load(tmp_path).tracks.overlays[0].args[1] in load(tmp_path).assets
    assert Path(cli("render", "--proxy")["path"]).is_file()
    cli("run", "unknown", code=2)


def test_stdin_and_gc(cli, tmp_path, monkeypatch):
    from io import StringIO

    cli("init", video("src.mp4"))
    monkeypatch.setattr(sys, "stdin", StringIO("edge k1 end c0@1s\ntext screen@0.5s hello\n"))
    cli("do")
    assert cli("show", "at", "f15")["active"][0]["from_f"] == 15
    cli("do", "zoom k1 invalid", code=2)
    assert load(tmp_path).rev == 2
    assert cli("cache", "verify")["invalid"] == []
    assert cli("cache", "gc", "--max-gb", "0")["removed"] == []
    assert "help" in cli("--help")


def test_creative(cli, tmp_path):
    import numpy as np

    video("a.mp4", 0)
    video("b.mp4")
    cli("init", "a.mp4", "b.mp4")
    cli("do", "edge k1 end c0@1.5s speed=1.5", "edge k2 start c1@0.5s lead=0.25")
    assert cli("show", "map")["duration_s"] == 2.5
    with Image.open(cli("look", "storyboard")["path"]) as sheet:
        assert sheet.size == (600, 332)
    assert cli("look", "join", "j1") == cli("look", "join", "k2")
    path = Path(cli("render", "--proxy")["path"])
    assert grid(path, probe(path).streams[0]) == (75, False)
    x = media.decode_mono(path, 16000)
    assert np.max(np.abs(x[1600:9600])) < 0.001
    assert np.max(np.abs(x[12800:15200])) > 0.04
    assert cli("listen", "joins")["joins"][0]["join"] == "j1"


def test_tools_and_project(cli, tmp_path, monkeypatch, capsys):
    root = tmp_path / "edit"
    Path("script").write_text("private\nscript")
    cli("-C", root, "init", video("src.mp4"), "--script", "script")
    status = cli("show", "--project", root)
    assert status["script_lines"] == 2 and "script" not in status["over"]
    monkeypatch.setattr(sys, "argv", ["ve", "-C", str(root), "do", "drop k1", "--dry"])
    assert main() == 0
    dry = json.loads(capsys.readouterr().out)
    assert dry["rev"] == 1 and dry["data"]["would_rev"] == 2
    monkeypatch.chdir(root)
    folder = Path(".ve/tools")
    folder.mkdir()
    (folder / "bad.py").write_text("open('ran','w').close()\nraise Exception('oops')")
    (folder / "invalid.py").write_text(
        'from vedit.v2.tools.registry import ToolSpec,Result,Op\nTOOL=ToolSpec("invalid","test",{},lambda c,p:Result({},(Op("zoom",("0s","oops")),)))'
    )
    cli("tools")
    assert not Path("ran").exists()
    monkeypatch.setattr(sys, "argv", ["ve", "tools", "--trust-project-tools"])
    assert main() == 0
    assert json.loads(capsys.readouterr().out)["findings"][0]["code"] == "BROKEN_TOOL"
    cli("run", "invalid", "--trust-project-tools", code=2)
    cli("run", "html", "file=plate.html", code=2)
    cli("run", "html", "bad", code=2)
    cli("run", "match-voice", "ref=9", code=2)
    cli("do", "sfx 0s absent.wav", "music 0s absent.mp3")
    cli("run", "match-voice", "ref=k1")
    assert len(load(root).tracks.audio_fx[0].args) == 2
    for mode in ("cuts", "tracks"):
        result = cli("show", mode, "--limit", "0")
        assert result["total"] and result["truncated"]


def test_writers(cli, tmp_path):
    import subprocess

    cli("init", video("src.mp4"))
    processes = [
        subprocess.Popen([sys.executable, "-m", "vedit.v2.cli", "do", f"text 0s {i}", "--rev", "1"], stdout=subprocess.PIPE)
        for i in range(2)
    ]
    results = [json.loads(p.communicate(timeout=20)[0]) for p in processes]
    assert sorted(p.returncode for p in processes) == [0, 2]
    assert [r["error"] for r in results if not r["ok"]] == ["Stale revision"]
    assert len(load(tmp_path).tracks.texts) == 1


@pytest.mark.parametrize("key", ["activeDialogue", "cleanDialogue"])
def test_clean_frames(cli, tmp_path, key):
    from vedit.v2.core.timeline import audio_sources, compile_timeline

    video("a.mp4")
    video("clean.mp4")
    piece = dict(
        assetId="x", sourceStartFrame=30, sourceEndFrame=90, sourceStartSec=0, sourceEndSec=2, timelineStartFrame=0, timelineEndFrame=60
    )
    h = dict(
        kind="klippt-source-handoff",
        version=4,
        sources=[dict(assetId="x", screen=dict(file="a.mp4"), microphone=dict(file="a.mp4"), system=dict(file="a.mp4"))],
        edit=dict(clean=dict(pieces=[piece])),
    )
    h[key] = dict(file="clean.mp4")
    Path("handoff.json").write_text(json.dumps(h))
    cli("init", "handoff.json", "--clean")
    t = compile_timeline(load(tmp_path), {})
    assert t.frames == 30 and t.shots[0].start_s == 0.5
    assert {s.id: s.offset_s for s in audio_sources(t, t.shots[0])} == {"dialogue": 0.5, "c0.system": 0}


def test_internal_and_bounds(cli, tmp_path, monkeypatch, capsys):
    from vedit.v2 import cli as app

    cli("init", video("a.mp4"))
    cli("do", *[f"place 0s file{i}.html" for i in range(7)])
    monkeypatch.setattr(sys, "argv", ["ve", "show"])
    assert main() == 0
    data = json.loads(capsys.readouterr().out)
    assert len(data["findings"]) == 5 and data["findings_total"] == 7

    def broken(_):
        raise RuntimeError("bug")

    monkeypatch.setattr(app, "dispatch", broken)
    assert main() == 1
    assert json.loads(capsys.readouterr().out) == dict(
        ok=False, code="INTERNAL", error="RuntimeError: bug", fix="Report bug or inspect stderr"
    )


def test_project_relative_and_final(cli, tmp_path):
    root = tmp_path / "edit"
    root.mkdir()
    video(root / "a.mp4")
    cli("init", root / "a.mp4", "-C", root)
    cli("do", "music 0s a.mp4", "-C", root)
    proxy_path = Path(cli("-C", root, "render", "--proxy", "--out", "review.mp4")["path"])
    assert proxy_path == root / "review.mp4"
    cli("check", "--final", "-C", root, code=4)
    path = Path(cli("-C", root, "render", "--final", "--out", "final.mp4")["path"])
    assert path == root / "final.mp4"
    assert cli("check", "--final", "-C", root)["render_verified"]
    path.write_bytes(b"corrupt")
    cli("-C", root, "check", "--final", code=4)
    cli("-C", root, "do", "drop k1", "--rev", "2")
    cli("-C", root, "undo")
    assert load(root).rev == 4 and len(load(root).cuts) == 1


@pytest.mark.parametrize("wrapper", [None, "samples", "events", "points"])
def test_cursor_zoom(cli, tmp_path, wrapper):
    cli("init", video("src.mp4"))
    rows = [
        dict(timeMs=t, cx=x, cy=0.35, interactionType="click", **flags)
        for t, x, flags in [
            (0, 0.1, dict(visible=False)),
            (20, 0.1, dict(directionExcluded=True)),
            (30, 2, {}),
            (300, 0.7, {}),
            (350, 0.74, {}),
        ]
    ]
    rows.extend(dict(timeMs=t, cx=0.2, cy=0.8) for t in (1100, 1400, 1750))
    Path("src.mp4.cursor.json").write_text(json.dumps({wrapper: rows} if wrapper else rows))
    args = ("run", "cursor-zoom", "min_dur=0.5")
    assert cli(*args, "max_zooms=1", "--dry")["zooms"] == 1
    assert not load(tmp_path).tracks.zooms
    assert cli(*args, "target=0s-1s")["zooms"] == 1
    assert cli(*args)["zooms"] == 1
    assert cli(*args)["zooms"] == 0
    assert [z.args[-2:] for z in load(tmp_path).tracks.zooms] == [("fx=0.720", "fy=0.350"), ("fx=0.200", "fy=0.800")]


def test_animated_plate(cli, tmp_path):
    from msgspec.structs import replace

    from vedit.v2.core.schema import Canvas
    from vedit.v2.core.timeline import compile_timeline
    from vedit.v2.render import render
    from vedit.v2.store import save

    cli("init", video("src.mp4"))
    save(tmp_path, replace(load(tmp_path), rev=2, canvas=Canvas(320, 180, 30)), CommitInfo("init", "2026-01-01T00:00:00Z"))
    Path("a.html").write_text("""<style>body{margin:0}</style><canvas width="160" height="180"></canvas><script>
    const gl=document.querySelector('canvas').getContext('webgl',{preserveDrawingBuffer:true});
    window.__veFrame=i=>gl.clearColor(i<2?1:0,0,i<2?0:1,1);
    window.__veSeek=()=>gl.clear(gl.COLOR_BUFFER_BIT);
    </script>""")
    args = ("run", "html", "file=a.html", "target=0s", "dur=0.3s", "fps=10")
    cli(*args, "--dry")
    assert not load(tmp_path).assets
    data = cli(*args)
    assert (data["unique_frames"], data["total_frames"]) == (2, 3)
    doc = load(tmp_path)
    asset = doc.assets[data["asset"]]
    assert asset.kind == "plate_video"
    raw = media.run(["ffmpeg", "-v", "error", "-i", asset.path, "-f", "rawvideo", "-pix_fmt", "rgba", "-"]).stdout
    assert len(raw) == 320 * 180 * 4 * 3
    assert raw[4 * 300 + 3] == 0
    assert [raw[i * 320 * 180 * 4 : i * 320 * 180 * 4 + 4] for i in range(3)] == [
        bytes.fromhex(c) for c in ("ff0000ff", "ff0000ff", "0000ffff")
    ]
    clip = render(compile_timeline(doc, {}), tmp_path / "out.mp4", backend="ffmpeg")
    rgb = media.run(["ffmpeg", "-v", "error", "-i", clip, "-frames:v", "10", "-pix_fmt", "rgb24", "-f", "rawvideo", "-"]).stdout

    def pixel(frame, x):
        p = ((frame * 180 + 30) * 320 + x) * 3
        return tuple(rgb[p : p + 3])

    assert pixel(0, 20)[0] > 230 and pixel(5, 20)[0] > 230 and pixel(6, 20)[2] > 230
    assert pixel(0, 300)[1] > 120 and pixel(9, 20)[2] < 100
    # Frame five still holds the second red plate frame at 10 fps.
    still = render(compile_timeline(doc, {}), tmp_path / "held.png", start=5, end=6, backend="ffmpeg")
    assert Image.open(still).getpixel((20, 30))[0] > 230


def test_reingest_repairs_truncated_normalization(tmp_path):
    from vedit.v2.cache import Cache
    from vedit.v2.probe import track

    source = Path(video(tmp_path / "camera.mp4", vfr=True))
    cache = Cache(tmp_path)
    try:
        normalized = Path(track(cache, source, "c0", "camera").media)
        normalized.write_bytes(b"partial")
        recovered = track(cache, source, "c0", "camera")
        assert recovered.frames == 60 and recovered.fps_num == 30
        assert cache.verify() == []
    finally:
        cache.db.close()


def test_changed_vfr_input_never_publishes_under_original_hash(tmp_path, monkeypatch):
    from vedit.v2.cache import Cache
    from vedit.v2.core.schema import Refused
    from vedit.v2.probe import track

    source = Path(video(tmp_path / "source.mp4", vfr=True))
    other = Path(video(tmp_path / "other.mp4", volume=0.25, vfr=True))
    cache = Cache(tmp_path)
    run = media.run

    def swap(args, **kwargs):
        if args[0] == "ffmpeg":
            other.replace(source)
        return run(args, **kwargs)

    monkeypatch.setattr(media, "run", swap)
    try:
        with pytest.raises(Refused, match="changed"):
            track(cache, source, "c0", "screen")
        assert not list((cache.root / "cfr").iterdir())
        assert cache.status()["count"] == 0
    finally:
        cache.db.close()


@pytest.mark.parametrize(
    "data",
    [
        b"{",
        b"[]",
        b'{"version":4}',
        b'{"kind":"klippt-source-handoff","version":4,"sources":[],"edit":{"full":{"pieces":[]}},"transcript":{"transcripts":2}}',
    ],
)
def test_bad_handoff_is_refused_before_project_creation(cli, tmp_path, data):
    path = tmp_path / "handoff.json"
    path.write_bytes(data)
    assert "handoff" in cli("init", path, code=2)["error"].lower()
    assert path.read_bytes() == data
    assert not (tmp_path / "ve.json").exists()
    assert not (tmp_path / ".ve/history").exists()


@pytest.mark.parametrize("order", [("screen.mp4", "cam.mp4"), ("cam.mp4", "screen.mp4")])
def test_split_pair(cli, tmp_path, order):
    for name in order:
        video(name)
    cli("init", *order, "--preset", "split")
    doc = load(tmp_path)
    assert [(c.id, c.source) for c in doc.cuts] == [("k1", "c0")]
    assert {k: (s.role, s.group, Path(s.path).name) for k, s in doc.sources.items()} == {
        "c0": ("screen", "c0", "screen.mp4"),
        "c0.camera": ("camera", "c0", "cam.mp4"),
    }


def test_grouped_takes(cli, tmp_path):
    video("a.mp4")
    cli("init", "CAM:a.mp4", "a.mp4", "sys=a.mp4", "screen=a.mp4", "camera=a.mp4", "mic=a.mp4", "dialogue=a.mp4")
    doc = load(tmp_path)
    assert [(c.id, c.source) for c in doc.cuts] == [("k1", "c0"), ("k2", "c1")]
    assert {k: (s.role, s.group) for k, s in doc.sources.items()} == {
        "c0": ("screen", "c0"),
        "c0.camera": ("camera", "c0"),
        "c0.system": ("system", "c0"),
        "c1": ("screen", "c1"),
        "c1.camera": ("camera", "c1"),
        "c1.microphone": ("microphone", "c1"),
        "c1.dialogue": ("dialogue", "c1"),
    }


def test_primary_cameras_and_duplicate_role(cli, tmp_path):
    video("a.mp4")
    assert "Duplicate camera" in cli("init", "screen=a.mp4", "camera=a.mp4", "webcam=a.mp4", code=2)["error"]
    cli("init", "camera:a.mp4", "camera=a.mp4")
    doc = load(tmp_path)
    assert [c.source for c in doc.cuts] == ["c0", "c1"]
    assert all(s.role == "camera" and s.group == key for key, s in doc.sources.items())


@pytest.mark.parametrize("arg", ["missing.mp4", "mic=missing.wav", "handoff.json", "."])
def test_missing_init(cli, arg):
    result = cli("init", arg, code=2)
    assert result["code"] == "REFUSED"
    assert result["error"].startswith("No handoff.json" if arg == "." else "Missing media file:")


def test_branch_tools(cli, tmp_path):
    from vedit.v2.core.ops import versioned

    cli("init", video("src.mp4"))
    cli("do", "version punchy")
    cli("do", "keep c0@0s c0@1s", "--alt", "punchy")
    Path("plate.html").write_text("<p>Test</p>")
    html = ("run", "html", "target=punchy:k1", "file=plate.html", "dur=0.3s", "fps=10")
    assert "--alt" in cli("run", "--alt", "punchy", "html", "--help")["help"]
    assert cli(*html, "--alt", "unknown", code=2)["error"] == "Unknown version"
    before = load(tmp_path)
    cli(*html, "--alt", "punchy", "--dry")
    assert load(tmp_path) == before
    cli(*html, "--alt", "punchy")
    media.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "sine=f=1100:r=48000:d=7", "song.wav"])
    cli("run", "music-bed", "from=k1", "to=punchy:k1", "file=song.wav", "fade=0.2s", "--alt", "punchy")
    doc = load(tmp_path)
    assert not doc.tracks.overlays and not doc.tracks.music
    branch = versioned(doc, "punchy")
    assert len(branch.tracks.overlays) == len(branch.tracks.music) == 1
    asset = branch.tracks.overlays[0].args[1]
    assert asset in doc.assets
    cli("do", "promote punchy")
    main_doc = load(tmp_path)
    assert [item.args[1] for item in main_doc.tracks.overlays] == [asset]
    assert len(main_doc.tracks.music) == 1


def test_usage_in_refusals(cli):
    cli("init", video("src.mp4"))
    music = cli("do", "music 0s song.wav duck=on", code=2)
    assert "Wrong arguments for music: unknown option duck=on" in music["error"]
    assert "music PIN FILE" in music["fix"] and "duck 0s track=music" in music["fix"]
    for line in ("duck 0s gain=-5", "duck 0s track=foo"):
        assert "track=all|system|music" in cli("do", line, code=2)["fix"]
    batch = cli("do", "promote punchy", "drop k1", code=2)
    assert batch["error"].startswith("Use a standalone branch operation")
    assert 've do "promote NAME"' in batch["fix"]


def test_reject_incomplete_pair_before_saving(cli, tmp_path):
    video("interface-demo.mp4")
    media.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "sine=d=1", "audio.wav"])
    for args in (("mic=audio.wav",), ("interface-demo.mp4", "audio.wav", "--preset", "split"),
                 ("interface-demo.mp4", "--script", "missing.txt")):
        assert cli("init", *args, code=2)["code"] == "REFUSED"
        assert not (tmp_path / "ve.json").exists()
    video("me.mp4")
    result = cli("init", "interface-demo.mp4", "me.mp4", "--preset", "split")
    assert result["sources"] == {"c0": "screen", "c0.camera": "camera"}
    assert load(tmp_path).sources["c0"].path.endswith("interface-demo.mp4")


def test_failed_alt_tool_keeps_edit_on_alt(cli, monkeypatch):
    import shlex

    cli("init", video("src.mp4"))
    cli("do", "version demo")
    Path("p.html").write_text("<p>Test</p>")

    def fail(*args, **kwargs):
        raise OSError("unavailable")

    monkeypatch.setattr(media, "run", fail)
    result = cli("run", "html", "--alt", "demo", "file=p.html", "target=0s", code=2)
    assert "Chrome rasterization failed" in result["error"]
    assert shlex.split(result["fix"]) == ["ve", "do", "place 0s plate.png", "--alt", "demo"]


def test_schema_teaches_trim_and_text_duration(cli, tmp_path):
    cli("init", video("src.mp4"))
    schema = cli("show", "schema")
    assert "append" in schema["keep"] and "edge k1 end" in schema["keep"]
    assert "dur=" in schema["text"]
    cli("do", "edge k1 end c0@1.5s", "text 0s Hello dur=1s")
    assert len(load(tmp_path).cuts) == 1
    assert cli("show", "at", "0.5s")["active"][0]["to_f"] == 30


@pytest.mark.parametrize("fail", [False, True])
def test_match_voice_overlaps_short_cuts_in_timeline_order(cli, monkeypatch, fail):
    from threading import Event

    from vedit.v2 import inspect
    from vedit.v2.core.schema import Refused

    cli("init", video("a.mp4"), video("b.mp4", 0.5), "--preset", "short")
    monkeypatch.setattr(media, "_cpus", lambda: 2)
    second_done = Event()
    render_slice = inspect.audio_slice
    clips = []

    def out_of_order(t, start, end, folder):
        clip = render_slice(t, start, end, folder)
        clips.append(clip)
        if t.shots[0].id == "k1":
            assert second_done.wait(timeout=5)
        else:
            second_done.set()
        if fail:
            raise Refused(f"Failed {t.shots[0].id}", "Retry")
        return clip

    monkeypatch.setattr(inspect, "audio_slice", out_of_order)
    before = Path("ve.json").read_bytes()
    if fail:
        assert cli("run", "match-voice", code=2)["error"] == "Failed k1"
    else:
        result = cli("run", "match-voice", "--dry")
        assert result["reference"] == "k1"
        assert list(result["clips"]) == ["k1", "k2"]
        assert result["clips"]["k2"]["gain_db"] == pytest.approx(6.02, abs=0.15)
    assert Path("ve.json").read_bytes() == before
    assert len(clips) == 2 and not any(p.exists() for p in clips)
