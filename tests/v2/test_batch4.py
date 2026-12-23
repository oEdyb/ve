import json
import sys
from pathlib import Path

import pytest
from msgspec.structs import replace
from PIL import Image

from vedit import media
from vedit.v2.cli import main
from vedit.v2.core.diff import diff_docs
from vedit.v2.core.ops import WordTiming, apply_batch, apply_ops, parse_op, versioned
from vedit.v2.core.scene import klippt_unsupported
from vedit.v2.core.schema import Canvas, Conflict, CutItem, ProjectDoc, Refused, SourceTrack, VersionPatch
from vedit.v2.core.swarm import check_merge, check_scope
from vedit.v2.core.timeline import compile_timeline
from vedit.v2.render import render

SRC = SourceTrack("c0", "screen", "base.mp4", width=160, height=90, duration_s=6, group="a", audio=True)
CAM = replace(SRC, id="cam", role="camera", audio=False)
DOC = ProjectDoc(
    state="edited",
    canvas=Canvas(160, 90, 30, 1),
    sources={"c0": SRC, "cam": CAM},
    cuts=tuple(CutItem(f"k{i + 1}", "c0", f"{i}s", f"{i + 1}s") for i in range(5)),
)
WORDS = {"c0": [WordTiming(0, 0.2, "hello"), WordTiming(0.3, 0.4, "world")]}


def edit(doc, *lines):
    return apply_ops(doc, [parse_op(x) for x in lines], words=WORDS)[0]


def findings(doc, code):
    return [f for f in compile_timeline(doc, WORDS).findings if f.code == code]


@pytest.mark.parametrize(
    "fx,expected",
    [
        ("-65dB", True),
        ("-24dB", True),
        ("-18dB", False),
        ("-65dB ramp=50ms", False),
        ("-65dB ramp=100ms", True),
        ("-65dB track=system", False),
        ("-24dB ramp=1s", False),
    ],
)
def test_gain(fx, expected):
    rows = findings(edit(DOC, f"audio-fx k1 gain={fx}"), "MUTED_SPEECH")
    assert bool(rows) == expected
    if expected:
        assert len(rows) == 1 and rows[0].at == "k1:afx1" and "hello" in rows[0].msg


def test_stacked():
    doc = edit(DOC, "audio-fx k1 gain=-18dB", "audio-fx 0s gain=-6dB dur=1s")
    (row,) = findings(doc, "MUTED_SPEECH")
    assert row.at == "k1:afx1" and "-24dB" in row.msg
    accepted = edit(doc, "accept MUTED_SPEECH k1:afx1")
    assert not findings(accepted, "MUTED_SPEECH")
    for line in ("audio-fx 0s gain=-8dB dur=1s", "edge k1 end c0@0.8s"):
        assert findings(edit(accepted, line), "MUTED_SPEECH")
    assert not findings(edit(doc, "audio-fx k1 gain=3dB track=microphone"), "MUTED_SPEECH")


def test_receipt(project, monkeypatch, capsys):
    def ve(*ops, ok=True):
        monkeypatch.setattr(sys, "argv", ["ve", "do", *ops])
        status = main()
        data = json.loads(capsys.readouterr().out)
        assert (status == 0) == ok, data
        return data

    Path("words.json").write_text(json.dumps(dict(words=[dict(startSec=0.1, endSec=0.3, text="hello")])))
    ve("drop k2", "words c0 words.json")
    assert "MUTED_SPEECH" in ve("audio-fx k1 gain=-65dB")["data"]["flow"][0]["issues"]
    assert ve("audio-fx k1 gain=-60dB")["data"]["flow"]
    assert "Fades exceed plate duration" in str(ve("place k1 a.mp4 fade=7s", ok=False))


def test_camera():
    assert not findings(DOC, "CAM_DROPPED")
    assert not findings(replace(DOC, cuts=DOC.cuts[:1]), "CAM_DROPPED")
    doc = edit(DOC, "layout k1 split", "layout k3 camera")
    (row,) = findings(doc, "CAM_DROPPED")
    assert row.at == "k2" and "layout k2 split" in row.fix
    assert [f.at for f in findings(edit(doc, "cam k2 full"), "CAM_DROPPED")] == ["k4", "k5"]
    restored = edit(doc, "layout k2 screen", "cam k2 full")
    assert [f.at for f in findings(restored, "CAM_DROPPED")] == ["k4", "k5"]
    majority = edit(doc, "layout k4 split")
    assert [f.at for f in findings(majority, "CAM_DROPPED")] == ["k2", "k5"]
    accepted = edit(doc, "accept CAM_DROPPED k2")
    assert not findings(accepted, "CAM_DROPPED")
    assert findings(edit(accepted, "edge k2 end c0@1.8s"), "CAM_DROPPED")


@pytest.mark.parametrize("layout", ["inset-br", "camera", "split"])
@pytest.mark.parametrize("cam", [None, replace(CAM, duration_s=0.9), replace(CAM, offset_s=0.1)])
def test_missing_camera(layout, cam):
    doc = replace(DOC, cuts=DOC.cuts[:1], sources={"c0": SRC, **({"cam": cam} if cam else {})})
    doc = edit(doc, f"layout k1 {layout}")
    (row,) = findings(doc, "CAM_DROPPED")
    assert "missing or ended" in row.msg
    doc = edit(doc, "accept CAM_DROPPED k1")
    assert not findings(doc, "CAM_DROPPED")
    assert findings(edit(doc, "layout k1 full"), "CAM_DROPPED")


def test_sections():
    doc = edit(DOC, "section one k1", "section raw raw=c0@1s-2s", "section both k1-k2")
    assert [f.at for f in findings(edit(doc, "drop k1"), "SECTION_DRIFT")] == ["one"]
    assert [f.at for f in findings(edit(doc, "move k2 0"), "SECTION_DRIFT")] == ["both"]


@pytest.mark.parametrize(
    "args",
    [
        "j0 dip",
        "j5 dip",
        "k1 dip",
        "k1:k3 dip",
        "k1:k2 fade-in",
        "j1 fade-out",
        "k1 fade-in dur=0s",
        "k1 fade-in color=black,scale=10",
        "k1 fade-out color=#fff",
    ],
)
def test_invalid(args):
    with pytest.raises(Refused):
        edit(DOC, "transition " + args)


def test_join():
    doc = edit(DOC, "transition j2 dip")
    assert doc == edit(DOC, "transition k2:k3 dip")
    assert doc.tracks.transitions[0].args[0] == "k2:k3"
    assert diff_docs(DOC, doc) == {"transitions": "+1"}
    t = compile_timeline(doc, {})
    assert t.shots == compile_timeline(DOC, {}).shots and t.frames == 150
    assert t.pins[0][1:] == (54, 66)
    assert compile_timeline(edit(doc, "drop k1"), {}).pins[0][1:] == (24, 36)
    for line in ("move k4 2", "drop k2"):
        assert findings(edit(doc, line), "PIN_DRIFT")
    assert not edit(doc, "remove trn1").tracks.transitions
    assert "transition requires FFmpeg" in klippt_unsupported(t)
    ops = (parse_op("transition j2 dip"),)
    check_scope(["visuals"], ops, compile_timeline(DOC, {}), t, {})
    check_scope(["k2,k3"], ops, compile_timeline(DOC, {}), t, {})
    for scope in ("audio", "k2"):
        with pytest.raises(Refused):
            check_scope([scope], ops, compile_timeline(DOC, {}), t, {})
    with pytest.raises(Conflict):
        check_merge(DOC, doc, ops, [], {})
    check_merge(DOC, doc, (parse_op("transition j4 dip"),), [], {})


@pytest.fixture
def visual(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for path, color in [("base.mp4", "black"), ("white.mp4", "white")]:
        media.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", f"color={color}:s=160x90:r=30:d=3", "-c:v", "libx264", path])
    Image.new("RGB", (160, 90), "white").save("white.png")
    return replace(
        DOC, sources={"c0": replace(SRC, audio=False)}, cuts=(CutItem("k1", "c0", "f0", "f12"), CutItem("k2", "c0", "f12", "f60"))
    )


def levels(t, name, **kwargs):
    out = render(t, Path.cwd() / name, backend="ffmpeg", **kwargs)
    return list(media.run(["ffmpeg", "-v", "error", "-i", out, "-vf", "scale=1:1,format=gray", "-f", "rawvideo", "-"]).stdout)


@pytest.mark.parametrize("asset", ["white.png", "white.mp4"])
@pytest.mark.parametrize("depth", ["front", "screen"])
def test_plate(visual, asset, depth):
    doc = edit(visual, f"place k1 {asset} to=k2 fade=0.8s,0.4s depth={depth}")
    t = compile_timeline(doc, {})
    assert "place fade= requires FFmpeg" in klippt_unsupported(t)
    assert findings(edit(doc, "edge k2 end c0@1s"), "PIN_DRIFT")
    full = levels(t, "full.mp4")
    assert [full[i] for i in (0, 12, 24, 48, 54, 59)] == pytest.approx([0, 128, 255, 255, 128, 21], abs=5)
    assert levels(t, "part.mp4", start=7, end=57) == pytest.approx(full[7:57], abs=4)
    assert levels(t, "still.png", start=12, end=13) == pytest.approx([128], abs=4)


def test_transition_pixels(visual):
    doc = edit(
        visual, "transition j1 dip color=white", "transition k2 fade-out color=white", "transition k1 fade-in color=#112233 dur=0.2s"
    )
    t = compile_timeline(doc, {})
    counts = []
    full = levels(t, "full.mp4", on_chunks=counts.append)
    assert [full[i] for i in (0, 6, 9, 12, 15, 18, 48, 54, 59)] == pytest.approx([31, 0, 128, 255, 128, 0, 0, 128, 234], abs=5)
    assert levels(t, "part.mp4", start=3, end=58) == pytest.approx(full[3:58], abs=4)
    for i in (3, 9, 15, 54):
        assert levels(t, "still.png", start=i, end=i + 1) == pytest.approx([full[i]], abs=4)
    levels(t, "again.mp4", on_chunks=counts.append)
    assert counts[-1]["reused"] == 2
    levels(compile_timeline(edit(doc, "remove trn2"), {}), "changed.mp4", on_chunks=counts.append)
    assert counts[-1]["reused"] == 1


def test_branch_pair():
    _, _, patch = apply_batch(DOC, [parse_op("transition j2 dip")], "alt:")
    assert patch[0].args[0] == "k2:k3"
    base = replace(edit(DOC, "drop k1"), versions={"alt": VersionPatch(patch)})
    assert versioned(base, "alt").tracks.transitions[0].args[0] == "k2:k3"


def test_word_fraction_and_ramp_boundary():
    # At -48 dB the cosine reaches -24 at exactly two thirds of the ramp.
    # A 90 ms ramp covers 60 ms of a 200 ms word, below the percentage threshold.
    for ms, expected in [(89, False), (90, True)]:
        doc = edit(DOC, f"audio-fx k1 gain=-48dB ramp={ms}ms")
        assert bool(findings(doc, "MUTED_SPEECH")) == expected
    for ms, expected in [(51, False), (53, True)]:
        doc = edit(DOC, f"audio-fx 0.3s gain=-48dB ramp={ms}ms")
        assert bool(findings(doc, "MUTED_SPEECH")) == expected


def test_plate_cache(visual):
    from vedit.v2.play_cache import render_key
    from vedit.v2.render import _chunk_key

    a, b = (edit(visual, f"place k1 white.png to=k2 fade={fade}s") for fade in (0.3, 0.6))
    assert render_key(a) != render_key(b)
    x, y = compile_timeline(a, {}), compile_timeline(b, {})
    for shot in x.shots:
        assert _chunk_key(x, shot, False, "h264", "libx264") != _chunk_key(y, shot, False, "h264", "libx264")


def test_skip_transition_edges():
    from vedit.v2.core.swarm import integrate

    doc = edit(DOC, "transition j1 dip", "transition j2 dip", "transition k2 fade-in", "transition k2 fade-out")
    skip = "skip k2 c0@1.3s c0@1.6s"
    base = replace(doc, versions={"alt": VersionPatch((parse_op(skip),))})
    promoted, _ = integrate(base, parse_op("promote alt"), WORDS)
    for result, right in [(edit(doc, skip), "k6"), (versioned(base, "alt"), "alt:k1"), (promoted, "k6")]:
        assert [op.args[0] for op in result.tracks.transitions] == ["k1:k2", f"{right}:k3", "k2", right]
        assert not findings(result, "PIN_DRIFT")


def test_skip_fade_pixels(visual):
    doc = replace(visual, sources={"c0": replace(visual.sources["c0"], path="white.mp4")})
    doc = edit(doc, "transition k2 fade-out", "skip k2 c0@1s c0@1.2s")
    frames = levels(compile_timeline(doc, {}), "split.mp4")
    assert len(frames) == 54
    assert min(frames[:43]) >= 252
    assert frames[43:] == pytest.approx([255 * i / 12 for i in range(11, 0, -1)], abs=4)


def test_replace_transition(visual):
    doc = edit(visual, "transition j1 dip", "transition k1:k2 dip dur=0.8s color=white")
    (dip,) = doc.tracks.transitions
    assert dip.id == "trn1" and dip.args == ("k1:k2", "dip", "dur=0.8s", "color=white")
    assert levels(compile_timeline(doc, {}), "dip.mp4")[18] == pytest.approx(128, abs=4)
    doc = edit(doc, "transition k2 fade-in", "transition k2 fade-out", "transition k2 fade-in color=white")
    assert [op.args[1] for op in doc.tracks.transitions] == ["dip", "fade-out", "fade-in"]


def test_cutout_clean_base(tmp_path, monkeypatch):
    from vedit.v2.tools.builtin import cutout
    from vedit.v2.tools.registry import ToolCtx

    doc = edit(DOC, "layout k1 full", "transition k1 fade-in")
    ctx = ToolCtx(tmp_path, False, doc, compile_timeline(doc, {}))
    monkeypatch.setattr(Path, "exists", lambda self: True)

    def capture(base, *args, **kwargs):
        assert [op.name for op, _, _ in base.pins] == ["layout"]
        raise StopIteration

    monkeypatch.setattr(cutout, "render", capture)
    with pytest.raises(StopIteration):
        cutout.run(ctx, {"target": "0s"})


def test_repeated_framing():
    from vedit.v2.core.timeline import active_layout, segments

    doc = edit(DOC, "cam k1 full", "layout k1 split", "cam k1 full")
    t = compile_timeline(doc, {})
    assert active_layout(t, next(segments(t, 0, 30))[3]) == "full"
    assert len(doc.tracks.cam_modes) == 1


@pytest.mark.parametrize("own", ["split", "inset-br zoom=1.5 fx=0.475 fy=0.445 mirror=on", None])
def test_camera_fix(own):
    from vedit.v2.core.timeline import segments

    adjacent = "inset-bl zoom=1.2 fx=0.4 fy=0.6 mirror=on"
    doc = edit(DOC, "layout k1 full", f"layout k2 {adjacent}", "layout k4 full", "layout k5 full")
    if own:
        doc = edit(doc, f"layout k3 {own}")
    doc = edit(doc, "cam k3 screen")
    (row,) = findings(doc, "CAM_DROPPED")
    command = row.fix.split('"')[1]
    assert command == f"layout k3 {own or adjacent}"
    repaired = edit(doc, command)
    assert not findings(repaired, "CAM_DROPPED")
    active = next(segments(compile_timeline(repaired, {}), 60, 90))[3]
    assert active[-1].args == parse_op(command).args
    assert len(repaired.tracks.layouts) == 5


@pytest.mark.parametrize("color,proxy", [("white", False), ("#112233", True)])
def test_color_yuv_parity(visual, monkeypatch, color, proxy):
    from importlib import import_module

    media.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc2=s=160x90:r=30:d=2", "-c:v", "libx264", "pattern.mp4"])
    doc = replace(visual, sources={"c0": replace(visual.sources["c0"], path="pattern.mp4")})
    # Lossless capture isolates filter output from inter-frame codec decisions.
    run = media.run

    def lossless(args, **kwargs):
        args = list(args)
        if "-crf" in args:
            args[args.index("-crf") + 1] = "0"
        return run(args, **kwargs)

    monkeypatch.setattr(media, "run", lossless)
    monkeypatch.setattr(import_module("vedit.v2.render"), "_encoders", lambda codec: ["libx264"])
    w, h = (80, 44) if proxy else (160, 90)
    size = w * h * 3 // 2

    def frames(t, name, **kwargs):
        out = render(t, Path.cwd() / name, proxy=proxy, project_dir=Path.cwd(), backend="ffmpeg", **kwargs)
        raw = run(["ffmpeg", "-v", "error", "-i", out, "-pix_fmt", "yuv420p", "-f", "rawvideo", "-"]).stdout
        return [raw[i : i + size] for i in range(0, len(raw), size)]

    plain = frames(compile_timeline(doc, {}), "plain.mp4")
    t = compile_timeline(edit(doc, f"transition j1 dip color={color}"), {})
    full = frames(t, "full.mp4")
    assert len(full) == len(plain) == 60
    assert full[:6] == plain[:6] and full[18:] == plain[18:]
    tint = run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", f"color={color}:s={w}x{h}", "-frames:v", "1", "-f", "rawvideo", "-"]).stdout
    assert full[12] == tint
    for i in (9, 15):
        assert all(abs(2 * x - y - z) <= 1 for x, y, z in zip(full[i], plain[i], tint, strict=True))
    assert frames(t, "part.mp4", start=8, end=23) == full[8:23]
    if proxy:
        from vedit.v2.inspect import look_at

        for i in (15, 18):
            still = look_at(t, i, Path.cwd())
            rgb = run(
                [
                    "ffmpeg",
                    "-v",
                    "error",
                    "-f",
                    "rawvideo",
                    "-s",
                    f"{w}x{h}",
                    "-pix_fmt",
                    "yuv420p",
                    "-i",
                    "-",
                    "-pix_fmt",
                    "rgb24",
                    "-f",
                    "rawvideo",
                    "-",
                ],
                stdin=full[i],
            ).stdout
            with Image.open(still) as image:
                assert image.convert("RGB").tobytes() == rgb


def test_camera_dominant_framing():
    framing = "inset-br zoom=1.5 fx=0.475 fy=0.445 mirror=on"
    doc = edit(DOC, "layout k1 inset-br", f"layout k2 {framing}", f"layout k3 {framing}")
    row = next(f for f in findings(doc, "CAM_DROPPED") if f.at == "k5")
    assert row.fix.split('"')[1] == f"layout k5 {framing}"
