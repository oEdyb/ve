import wave
from array import array
from pathlib import Path

import pytest
from msgspec.structs import replace
from PIL import Image, ImageChops

from vedit import media
from vedit.v2.core.ops import parse_op
from vedit.v2.core.schema import AssetItem, Canvas, CutItem, ProjectDoc, Refused, SourceTrack, Tracks
from vedit.v2.core.timeline import compile_timeline
from vedit.v2.layers import _text_font, plate_input
from vedit.v2.render import render
from vedit.v2.tools import _animation


@pytest.fixture
def doc(tmp_path):
    path = tmp_path / "base.mkv"
    media.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=blue:s=360x200:d=1:r=30,drawbox=x=270:y=0:w=90:h=100:c=yellow:t=fill",
            "-c:v",
            "ffv1",
            path,
        ]
    )
    src = SourceTrack("c0", "screen", str(path), duration_s=1, width=360, height=200)
    return ProjectDoc(canvas=Canvas(360, 200), sources={"c0": src}, cuts=(CutItem("k1", "c0", "0s", "1s"),))


def still(doc, path: Path, start=0, proxy=False):
    return Image.open(render(compile_timeline(doc, {}), path, start=start, end=start + 1, backend="ffmpeg", proxy=proxy)).convert("RGB")


def test_focus(doc, tmp_path):
    tracks = Tracks(zooms=(parse_op("zoom k1 2 fx=1 fy=0"),))
    im = still(replace(doc, tracks=tracks), tmp_path / "zoom.png")
    assert im.getpixel((230, 160))[0] > 220
    assert im.getpixel((90, 160))[2] > 220


@pytest.mark.parametrize("legacy", [False, True])
def test_behind(doc, tmp_path, legacy):
    matte = tmp_path / "matte.mkv"
    media.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=black:s=360x200:r=30:d=0.6,format=gray,drawbox=x=130:y=40:w=100:h=130:c=white:t=fill",
            "-c:v",
            "ffv1",
            matte,
        ]
    )
    plate = tmp_path / "red.png"
    Image.new("RGB", (360, 200), "red").save(plate)
    key = "alpha-3-3-21" if legacy else "subject"
    suffix = "" if legacy else " matte=subject"
    tracks = Tracks(
        overlays=(parse_op("place f6 red depth=behind to=f18" + suffix),),
        texts=(parse_op("text f6 MMMMMMMMMMMMMM depth=behind to=f18" + suffix),),
    )
    assets = {"red": AssetItem(str(plate), "png", "")}
    doc = replace(doc, tracks=tracks, assets=assets)
    with pytest.raises(Refused, match="Unknown cutout matte subject" if not legacy else "No cutout alpha covering span") as err:
        still(doc, tmp_path / "missing.png", 9)
    assert err.value.fix == "ve run cutout target=f6-f18"
    assets[key] = AssetItem(str(matte), "alpha", "", "" if legacy else "3-21")
    im = still(doc, tmp_path / "behind.png", 9)
    assert im.getpixel((20, 80))[0] > 220
    assert im.getpixel((180, 90))[2] > 220
    assert im.crop((30, 140, 120, 165)).getchannel("G").getextrema()[1] > 200
    assert im.crop((140, 140, 220, 165)).getchannel("G").getextrema()[1] < 40
    proxy = still(doc, tmp_path / "proxy.png", 8, True)
    assert proxy.getpixel((90, 45))[2] > 220 and proxy.getpixel((10, 40))[0] > 220
    if not legacy:
        clip = render(compile_timeline(doc, {}), tmp_path / "layers.mp4", backend="ffmpeg")
        pixels = media.run(
            ["ffmpeg", "-v", "error", "-i", clip, "-vf", "crop=2:2:20:80", "-pix_fmt", "rgb24", "-f", "rawvideo", "-"]
        ).stdout
        assert [i for i in range(30) if pixels[i * 12] > 220] == list(range(6, 18))


@pytest.mark.parametrize("depth", ["front", "behind", "screen"])
def test_opaque_html_plate_renders_like_an_rgba_plate(doc, tmp_path, depth):
    # Chrome writes a fully opaque plate as RGB, and the plate keeps that format. It must render like the RGBA copy.
    page = tmp_path / "a.html"
    page.write_text("""<style>*{margin:0}div{position:absolute;inset:0}</style><div></div><script>
    window.__veFrame=i=>document.querySelector('div').style.background=['#f00','#0f0','#ff0'][i];</script>""")
    rgb, rgba, matte = tmp_path / "rgb.mkv", tmp_path / "rgba.mkv", tmp_path / "matte.mkv"
    _animation.animate(page, rgb, 360, 200, 0.1, 30, dict)
    media.run(["ffmpeg", "-v", "error", "-i", rgb, "-c:v", "png", "-pix_fmt", "rgba", rgba])
    for plate, fmt in ((rgb, b"rgb24"), (rgba, b"rgba")):
        assert media.run(["ffprobe", "-v", "error", "-show_entries", "stream=pix_fmt", "-of", "csv=p=0", plate]).stdout.strip() == fmt
    media.run(
        ["ffmpeg", "-v", "error", "-f", "lavfi", "-i"]
        + ["color=black:s=360x200:r=30:d=0.6,format=gray,drawbox=x=130:y=40:w=100:h=130:c=white:t=fill", "-c:v", "ffv1", matte]
    )
    frames = {}
    for plate in (rgb, rgba):
        op = parse_op(f"place f6 plate dur=0.1s depth={depth}" + (" matte=subject" if depth == "behind" else ""))
        assets = {"plate": AssetItem(str(plate), "plate_video", ""), "subject": AssetItem(str(matte), "alpha", "", "3-21")}
        shown = replace(doc, tracks=Tracks(overlays=(op,)), assets=assets)
        frames[plate] = [still(shown, tmp_path / f"{plate.stem}{i}.png", i) for i in (6, 7, 8)]
    assert [im.tobytes() for im in frames[rgb]] == [im.tobytes() for im in frames[rgba]]
    assert [tuple(v > 128 for v in im.getpixel((20, 20))) for im in frames[rgb]] == [(1, 0, 0), (0, 1, 0), (1, 1, 0)]


def test_cursor_source_clock(tmp_path, doc):
    from vedit.v2.tools.builtin.cursor_zoom import run
    from vedit.v2.tools.registry import ToolCtx

    path = tmp_path / "events.json"
    path.write_text('[{"timeMs":2500,"cx":0.1,"cy":0.7,"interactionType":"click"}]')
    src = replace(doc.sources["c0"], duration_s=10, offset_s=0.5)
    doc = replace(doc, sources={"c0": src}, cuts=(CutItem("k1", "c0", "0.5s", "1.5s"), CutItem("k2", "c0", "2s", "6s", speed=2)))
    ctx = ToolCtx(tmp_path, True, doc, compile_timeline(doc, {}))
    result = run(ctx, dict(file=path.name, min_dur="1", target="k2"))
    # One second of lead-in, then (2.5 + 0.5 - 2) / 2 = 0.5 s into k2.
    assert result.data["ops"][0].args == ("f30", "1.5", "dur=1.000s", "fx=0.100", "fy=0.700")


def test_behind_front_order_stale_and_moving_matte(doc, tmp_path):
    from vedit.v2.core.timeline import span_fingerprint

    # Moving matte: white 60px band shifts right by 10px every frame (starts at f3).
    matte = tmp_path / "moving.mkv"
    media.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=black:s=360x200:r=30:d=0.6,format=gray,geq=lum='if(between(X,20+N*10,80+N*10),255,0)'",
            "-c:v",
            "ffv1",
            matte,
        ]
    )
    red = tmp_path / "red.png"
    green = tmp_path / "green.png"
    Image.new("RGB", (360, 200), "red").save(red)
    Image.new("RGB", (360, 200), "lime").save(green)
    base_t = compile_timeline(doc, {})
    fp = span_fingerprint(base_t, 3, 21)

    # 1. Front overlay pinned BEFORE behind overlay must remain on top of both behind plate and subject.
    tracks = Tracks(
        overlays=(
            parse_op("place f6 green to=f18"),
            parse_op("place f6 red depth=behind to=f18"),
        )
    )
    assets = {
        "red": AssetItem(str(red), "png", ""),
        "green": AssetItem(str(green), "png", ""),
        "alpha-1-3-21": AssetItem(str(matte), "alpha", "", "3-21", fp),
    }
    layered = replace(doc, tracks=tracks, assets=assets)
    im = still(layered, tmp_path / "front_wins.png", 9)
    assert im.getpixel((100, 100))[1] > 220 and im.getpixel((100, 100))[0] < 40

    # 2. Stale fingerprint after editing cut must refuse cleanly (never silently reuse).
    edited = replace(
        doc,
        cuts=(CutItem("k1", "c0", "0.1s", "1s"),),
        tracks=Tracks(overlays=(parse_op("place f6 red depth=behind to=f18"),)),
        assets={"red": AssetItem(str(red), "png", ""), "alpha-1-3-21": AssetItem(str(matte), "alpha", "", "3-21", fp)},
    )
    with pytest.raises(Refused, match="Stale cutout alpha") as err:
        still(edited, tmp_path / "stale.png", 9)
    assert err.value.fix == "ve run cutout target=f6-f18"

    # 3. Moving matte frame-offset parity: partial start=12 render matches frame 12 of full render.
    behind_only = replace(
        doc,
        tracks=Tracks(overlays=(parse_op("place f6 red depth=behind to=f18"),)),
        assets={"red": AssetItem(str(red), "png", ""), "alpha-1-3-21": AssetItem(str(matte), "alpha", "", "3-21", fp)},
    )
    # At program frame 12, matte frame is 12 - 3 = 9 -> white subject band is X in [110, 170] (blue base),
    # while X=40 is background (red plate) and X=220 is background (red plate).
    part = still(behind_only, tmp_path / "part12.png", 12)
    assert part.getpixel((140, 100))[2] > 220
    assert part.getpixel((40, 100))[0] > 220
    assert part.getpixel((220, 100))[0] > 220


def test_inset_keeps_screen_and_mirrors_camera(doc, tmp_path):
    path = tmp_path / "cam.mkv"
    media.run(
        ["ffmpeg", "-v", "error", "-f", "lavfi", "-i"]
        + ["color=red:s=320x180:d=1:r=30,drawbox=x=0:y=0:w=160:h=180:c=lime:t=fill", "-c:v", "ffv1", path]
    )
    screen = replace(doc.sources["c0"], group="c0")
    cam = SourceTrack("c0.camera", "camera", str(path), duration_s=1, width=320, height=180, group="c0")
    doc = replace(doc, sources={"c0": screen, "c0.camera": cam})
    for name, x0, y0 in (("inset", 262, 142), ("inset-br", 262, 142), ("inset-bl", 8, 142), ("inset-tr", 262, 8), ("inset-tl", 8, 8)):
        im = still(replace(doc, tracks=Tracks(layouts=(parse_op(f"layout k1 {name}"),))), tmp_path / f"{name}.png", start=20)
        left, right = im.getpixel((x0 + 25, y0 + 25)), im.getpixel((x0 + 65, y0 + 25))
        assert left[0] > 200 and left[1] < 60  # red was on the right
        assert right[1] > 200 and right[0] < 60
        assert im.getpixel((x0, y0))[2] > 150  # rounded corner shows the screen
        assert im.getpixel((180, 150))[2] > 220
    im = still(replace(doc, tracks=Tracks(layouts=(parse_op("layout k1 camera mirror=on"),))), tmp_path / "full.png", start=20)
    assert im.getpixel((60, 90))[0] > 200 and im.getpixel((300, 90))[1] > 200


def test_layout_zoom_crops_the_mirrored_camera(doc, tmp_path):
    path = tmp_path / "cam.mkv"
    media.run(
        ["ffmpeg", "-v", "error", "-f", "lavfi", "-i"]
        + ["color=red:s=320x180:d=1:r=30,drawbox=x=0:y=0:w=160:h=180:c=lime:t=fill", "-c:v", "ffv1", path]
    )
    screen = replace(doc.sources["c0"], group="c0")
    cam = SourceTrack("c0.camera", "camera", str(path), duration_s=1, width=320, height=180, group="c0")
    doc = replace(doc, sources={"c0": screen, "c0.camera": cam})
    # Mirrored: red left, lime right. Zoom 2 at fx 0.25 shows only the red half, fx 0.75 only the lime half.
    for name, spot in (("inset", (308, 168)), ("camera mirror=on", (180, 100))):
        for fx, on, off in ((0.25, 0, 1), (0.75, 1, 0)):
            tracks = Tracks(layouts=(parse_op(f"layout k1 {name} zoom=2 fx={fx}"),))
            im = still(replace(doc, tracks=tracks), tmp_path / f"{name}{fx}.png", start=20)
            for x in (spot[0] - 20, spot[0] + 20):
                assert im.getpixel((x, spot[1]))[on] > 200 and im.getpixel((x, spot[1]))[off] < 60
    with pytest.raises(Refused):
        parse_op("layout k1 inset zoom=0.5")


def test_system_sound_blends_over_cuts_and_speech_does_not(doc, tmp_path):
    path = tmp_path / "tone.wav"
    media.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "sine=440:d=2", "-f", "lavfi", "-i", "sine=1330:d=2"]
              + ["-filter_complex", "[0][1]concat=n=2:v=0:a=1", path])  # fmt: skip

    def level(role: str, second: str, at: float) -> float:
        sources = {"c0": replace(doc.sources["c0"], group="c0", duration_s=4)}
        sources["c0." + role] = SourceTrack("c0." + role, role, str(path), duration_s=4, group="c0", audio=True)
        cuts = (CutItem("k1", "c0", "0s", "1s"), CutItem("k2", "c0", second, second.replace("1s", "2s").replace("3s", "4s")))
        wav = render(compile_timeline(replace(doc, sources=sources, cuts=cuts), {}), tmp_path / f"{role}{second}.wav", backend="ffmpeg")
        with wave.open(str(wav)) as f:
            f.setpos(round((at - 0.004) * 48000))
            x = array("h", f.readframes(384))
        return (sum(v * v for v in x) / len(x)) ** 0.5

    steady = level("system", "3s", 0.5)
    assert level("system", "3s", 1) == pytest.approx(steady, rel=0.15)  # two tones overlap at equal power
    assert level("system", "1s", 1) < steady * 1.1  # uncut sound gets no bump
    assert level("microphone", "3s", 1) < steady * 0.6  # speech keeps its short fade


@pytest.mark.parametrize(
    "spec",
    [
        "insett",
        "camera-mirror",
        "screen zoom=2",
        "split fx=0",
        "split mirror=off",
        "inset zoom=2s",
        "camera zoom=nan",
        "camera mirror=yes",
        "inset fy=1.1",
        "full fx=-1",
    ],
)
def test_bad_layout(spec):
    with pytest.raises(Refused):
        parse_op(f"layout k1 {spec}")


@pytest.mark.parametrize("height", [120, 240])
def test_direct_camera_fit(doc, tmp_path, height):
    from vedit.v2.core.scene import klippt_unsupported

    path = tmp_path / "cam.mkv"
    media.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            f"color=red:s=120x{height}:d=1:r=30,drawbox=x=0:y=0:w=60:h=ih:c=lime:t=fill",
            "-c:v",
            "ffv1",
            path,
        ]
    )
    cam = SourceTrack("cam", "camera", str(path), duration_s=1, width=120, height=height, group="a")
    screen = replace(doc.sources["c0"], group="a")

    def framed(spec, camera=cam):
        return replace(doc, sources={"c0": screen, "cam": camera}, tracks=Tracks(layouts=(parse_op("layout k1 " + spec),)))

    inset = framed("inset mirror=off")
    im = still(inset, tmp_path / "proxy.png", proxy=True)
    assert im.getpixel((135, 84))[1] > 200 and im.getpixel((171, 84))[0] > 200
    assert any("inset" in r for r in klippt_unsupported(compile_timeline(inset, {})))
    assert any("crop" in r for r in klippt_unsupported(compile_timeline(framed("full zoom=2"), {})))
    with pytest.raises(Refused, match="crop"):
        compile_timeline(framed("full zoom=61"), {})
    for missing in (replace(inset, sources={"c0": screen}), framed("inset", replace(cam, height=0))):
        assert still(missing, tmp_path / "missing.png").getpixel((308, 168))[2] > 220


def ink(im) -> tuple[list[tuple[int, int]], int, int]:
    """Rows of each line of white text, and its leftmost and rightmost pixel."""
    red, _, blue = im.split()
    white = ImageChops.darker(red, blue).point(lambda v: 255 * (v > 200))
    left, _, right, _ = white.getbbox()
    lit = [white.crop((0, y, white.width, y + 1)).getbbox() is not None for y in range(white.height)]
    starts = [y for y, on in enumerate(lit) if on and not (y and lit[y - 1])]
    stops = [y for y, on in enumerate([*lit, False]) if y and not on and lit[y - 1]]
    # The edge between the blue and yellow of the source blends into one pale row.
    return [(a, b) for a, b in zip(starts, stops, strict=True) if b - a > 1], left, right


@pytest.mark.parametrize(
    ("canvas", "text", "count"),
    [
        (Canvas(1280, 720), "HELLO THERE", 1),
        (Canvas(1280, 720), "THIS LINE IS TOO LONG FOR ONE ROW OF TEXT", 2),
        (Canvas(720, 1280), "THIS LINE IS TOO LONG FOR ONE ROW OF TEXT", 2),
        (Canvas(1280, 720), "THIS TEXT GOES ON AND ON " * 5, None),
        (Canvas(1280, 720), "W" * 40, None),
    ],
)
@pytest.mark.parametrize("proxy", [False, True])
def test_text_wraps_and_stays_in_the_picture(doc, tmp_path, canvas, text, count, proxy):
    im = still(replace(doc, canvas=canvas, tracks=Tracks(texts=(parse_op(f"text k1 {text}"),))), tmp_path / "text.png", proxy=proxy)
    rows, left, right = ink(im)
    assert left >= 0.05 * im.width and right <= 0.95 * im.width
    assert rows[-1][1] <= im.height
    if count is None:
        assert len(rows) > 2
    else:
        assert len(rows) == count
        # Capitals sit a little above the middle of their line.
        assert (rows[0][0] + rows[-1][1]) / 2 / im.height == pytest.approx(0.8, abs=0.01)
    size = im.width / 18
    assert all(b[0] - a[0] == pytest.approx(1.4 * size, abs=2) for a, b in zip(rows, rows[1:], strict=False))


def test_text_is_bold():
    assert "Bold" in _text_font("A").getname()[1]


@pytest.mark.parametrize(
    ("text", "coverage", "expected"),
    [
        ("A first", b"20-7e", "default"),
        ("A first", b"20-40 42-7e", "matched"),
        ("a\u0308", b"20-7e 308", "default"),
        ("a\u0308", b"20-7e e4", "matched"),
        ("A Öva på nästa", b"20-7e a0-377", "default"),
        ("A Öva på nästa", b"20-7e d6 e4-e5", "default"),
        ("A Öva på nästa", b"20-7e", "matched"),
        ("A Öva på nästa", b"20-40 42-7e a0-ff", "matched"),
        ("A Öva på nästa", b"20-7e d6 e4", "matched"),
        ("A Öva på nästa", b"20-7e a0-ff bad-range", "matched"),
        ("A Öva på nästa", b"20-7e a0-ff ff-a0", "matched"),
        ("A Öva på nästa", b"20-7e a0-110000", "matched"),
        ("A Öva på nästa", b"20-7e a0-ff\nother", "matched"),
        ("A Öva på nästa", b"20-7e a0-ff\xff", "matched"),
    ],
)
def test_caption_font_reuses_only_covered_characters(monkeypatch, tmp_path, text, coverage, expected):
    from types import SimpleNamespace

    from vedit.v2 import font_rules, layers

    layers._load_font.cache_clear()
    font_rules.caption_rules.cache_clear()
    font_rules._default_font.cache_clear()
    font_rules._font.cache_clear()
    calls = []

    config = tmp_path / "fonts.conf"
    config.write_text("<fontconfig/>")

    def match(args):
        if args == ["fc-conflist"]:
            return SimpleNamespace(stdout=f"+ {config}: No description\n".encode())
        calls.append(args[-1])
        return SimpleNamespace(stdout=b"default\n" + coverage if args[-1] == "sans:bold" else b"matched")

    monkeypatch.setattr(media, "run", match)
    monkeypatch.setattr(layers.ImageFont, "truetype", lambda path, size: path)
    assert layers._text_font(f"{text} 1") == layers._text_font(f"{text} 2") == expected
    assert layers._text_font("Next ✅") == "matched"
    assert len(calls) == (2 if expected == "default" else 4)
    assert "2705" in calls[-1]
    layers._load_font.cache_clear()
    font_rules.caption_rules.cache_clear()
    font_rules._default_font.cache_clear()
    font_rules._font.cache_clear()


@pytest.mark.parametrize("rules", ['<test name="charset"/>', None])
def test_caption_coverage_does_not_override_custom_font_rules(monkeypatch, tmp_path, rules):
    from types import SimpleNamespace

    from vedit.v2 import font_rules, layers

    config = tmp_path / "custom.conf"
    if rules:
        config.write_text(rules)

    def match(args):
        if args == ["fc-conflist"]:
            return SimpleNamespace(stdout=f"+ {config}: No description\n".encode())
        return SimpleNamespace(stdout=b"default\n20-7e a0-ff" if args[-1] == "sans:bold" else args[-1].encode())

    monkeypatch.setattr(media, "run", match)
    monkeypatch.setattr(layers.ImageFont, "truetype", lambda path, size: path)
    layers._load_font.cache_clear()
    font_rules.caption_rules.cache_clear()
    font_rules._default_font.cache_clear()
    font_rules._font.cache_clear()
    try:
        assert layers._text_font("A") == "sans:bold:charset=41"
        assert layers._text_font("B") == "sans:bold:charset=42"
        assert layers._text_font("Ö") == "sans:bold:charset=d6"
    finally:
        layers._load_font.cache_clear()
        font_rules.caption_rules.cache_clear()
        font_rules._default_font.cache_clear()
        font_rules._font.cache_clear()


def test_bitmap_caption_refuses_ffmpeg_and_keeps_native_fallback(monkeypatch, tmp_path):
    from vedit.v2 import layers

    def bitmap(text):
        raise OSError("invalid pixel size")

    monkeypatch.setattr(layers, "_text_font", bitmap)
    assert layers.scene_text("🔥") == (["🔥"], "sans-serif")
    with pytest.raises(Refused, match="font"):
        layers._drawtext("🔥", tmp_path, "caption", 960, 540, "")


def test_font_rules_invalidate_only_captioned_pictures(doc, monkeypatch):
    from vedit.v2 import font_rules, play_cache, render

    captioned = replace(doc, tracks=Tracks(texts=(parse_op("text 0s A dur=1s"),)))

    def keys(source):
        timeline = compile_timeline(source, {})
        return play_cache.render_key(source), render._chunk_key(timeline, timeline.shots[0], False, "h264", "libx264")

    plain = keys(doc)
    before = keys(captioned)
    monkeypatch.setattr(font_rules, "caption_rules", lambda: ("different", False))
    assert keys(doc) == plain
    assert all(a != b for a, b in zip(before, keys(captioned), strict=True))


def test_picture_keys_follow_the_selected_font_and_file(doc, tmp_path, monkeypatch):
    from vedit.v2 import font_rules, play_cache, render

    captioned = replace(doc, tracks=Tracks(texts=(parse_op("hook 0s hello dur=1s"),)))

    def keys():
        timeline = compile_timeline(captioned, {})
        return play_cache.render_key(captioned), render._chunk_key(timeline, timeline.shots[0], False, "h264", "libx264")

    face = tmp_path / "first.ttf"
    face.write_bytes(b"first")
    monkeypatch.setattr(font_rules, "_inventory", lambda: None)
    monkeypatch.setattr(font_rules, "font_path", lambda text: str(face))
    font_rules._faces.cache_clear()
    first = keys()
    font_rules._faces.cache_clear()  # A new process can select another installed face.
    face = tmp_path / "second.ttf"
    face.write_bytes(b"other")
    second = keys()
    assert all(a != b for a, b in zip(first, second, strict=True))
    face.write_bytes(b"replacement")
    assert all(a != b for a, b in zip(second, keys(), strict=True))
    font_rules._faces.cache_clear()


def test_preview_does_not_repeat_font_searches_for_dense_captions(doc, monkeypatch):
    from vedit.v2 import font_rules, play_cache

    calls = []

    def match(pattern, fmt):
        calls.append(pattern)
        return __file__

    texts = tuple(parse_op(f"text 0s {chr(0x4E00 + i)} dur=1s") for i in range(129))
    captioned = replace(doc, tracks=Tracks(texts=texts))
    monkeypatch.setattr(font_rules, "_match", match)
    font_rules._faces.cache_clear()
    font_rules._font.cache_clear()
    try:
        monkeypatch.setattr(font_rules, "_inventory", lambda: None)
        first = play_cache.render_key(captioned)
        assert len(calls) == 129
        assert play_cache.render_key(captioned) == first
        assert len(calls) == 129
    finally:
        font_rules._font.cache_clear()
        font_rules._faces.cache_clear()


@pytest.mark.parametrize("inventory", ["available", None])
def test_chunk_keys_do_not_repeat_font_searches_across_a_dense_timeline(doc, monkeypatch, inventory):
    from vedit.v2 import font_rules, render

    calls = []

    def match(pattern, fmt):
        calls.append(pattern)
        return __file__

    font_rules._faces.cache_clear()
    monkeypatch.setattr(font_rules, "_inventory", lambda: inventory)
    cuts = tuple(CutItem(f"k{i}", "c0", "0s", "1s") for i in range(129))

    class CountedTrack(tuple):
        hashes = 0

        def __hash__(self):
            self.hashes += 1
            return super().__hash__()

    texts = CountedTrack(parse_op(f"text {i}s {chr(0x4E00 + i)} dur=1s") for i in range(129))
    timeline = compile_timeline(replace(doc, cuts=cuts, tracks=Tracks(texts=texts)), {})
    monkeypatch.setattr(font_rules, "_match", match)
    font_rules._font.cache_clear()
    try:
        for _ in range(2):
            for shot in timeline.shots:
                render._chunk_key(timeline, shot, False, "h264", "libx264")
        assert len(calls) == (0 if inventory else 129)
        assert texts.hashes <= 1
    finally:
        font_rules._faces.cache_clear()
        font_rules._font.cache_clear()


def test_fallback_reuses_reloaded_tracks_and_evicts_the_least_recent(monkeypatch):
    from vedit.v2 import font_rules

    calls = []

    def select(text):
        calls.append(text)
        return __file__

    monkeypatch.setattr(font_rules, "_inventory", lambda: None)
    monkeypatch.setattr(font_rules, "font_path", select)
    tracks = [(parse_op(f"text 0s title{i} dur=1s"),) for i in range(9)]
    font_rules._faces.cache_clear()
    try:
        for track in tracks[:8]:
            font_rules.caption_stamp(track)
        font_rules.caption_stamp(tuple(list(tracks[0])))
        font_rules.caption_stamp(tracks[8])
        font_rules.caption_stamp(tracks[0])
        font_rules.caption_stamp(tracks[1])
        assert calls == [*(f"title{i}" for i in range(9)), "title1"]
    finally:
        font_rules._faces.cache_clear()


def test_font_inventory_tracks_locale_and_replaced_files(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from vedit.v2 import font_rules

    face = tmp_path / "font.ttf"
    face.write_bytes(b"first")
    monkeypatch.setattr(font_rules, "caption_rules", lambda: ("rules", True))
    monkeypatch.setattr(media, "run", lambda args: SimpleNamespace(stdout=str(face).encode()))

    def restart():
        font_rules._inventory.cache_clear()
        return font_rules._inventory()

    try:
        monkeypatch.setenv("FC_LANG", "en")
        first = restart()
        assert first and first == restart()
        monkeypatch.setenv("FC_LANG", "ja")
        second = restart()
        assert first != second
        face.write_bytes(b"replacement")
        assert restart() != second
    finally:
        font_rules._inventory.cache_clear()


def test_still_fade_holds_one_scaled_frame(doc, tmp_path):
    plate = tmp_path / "plate.png"
    Image.new("RGBA", (90, 50), (255, 0, 0, 127)).save(plate)
    op = parse_op("place f0 p to=f30 fade=0.1s")
    t = compile_timeline(replace(doc, assets={"p": AssetItem(str(plate), "png", "")}, tracks=Tracks(overlays=(op,))), {})
    _, _, _, chain = plate_input(t, op, 0, 30, 6, 24, 360, "30/1")
    # The entire window is between the fades. Overlay holds the first frame until the window ends.
    frames = media.run(["ffmpeg", "-v", "error", "-i", plate, "-vf", chain, "-fps_mode", "passthrough", "-f", "framemd5", "-"])
    assert len([line for line in frames.stdout.splitlines() if not line.startswith(b"#")]) == 1


@pytest.mark.parametrize("fade", ["0.13", "0.0000001"])
def test_still_fade_matches_dense_overlay(doc, tmp_path, fade):
    plate = tmp_path / "plate.png"
    Image.new("RGBA", (90, 50), (255, 0, 0, 127)).save(plate)
    op = parse_op(f"place f3 p to=f57 fade={fade}s,0.17s")
    t = compile_timeline(replace(doc, assets={"p": AssetItem(str(plate), "png", "")}, tracks=Tracks(overlays=(op,))), {})
    _, _, _, chain = plate_input(t, op, 3, 57, 0, 60, 360, "30/1")

    def composite(filters):
        graph = f"[1:v]{filters}[p];[0:v][p]overlay=0:(H-h)/2:enable='between(n,3,56)'"
        return media.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-f",
                "lavfi",
                "-i",
                "testsrc2=s=360x200:r=30:d=2",
                "-i",
                plate,
                "-filter_complex",
                graph,
                "-f",
                "framemd5",
                "-",
            ]
        ).stdout

    # Reference: loop and process all 54 frames, including every frame at constant opacity.
    dense = (
        "loop=loop=-1:size=1:start=0,trim=end_frame=54,format=rgba,settb=expr=1/30,setpts=N+1,"
        f"fade=t=in:st=0.033333333:d={fade}:alpha=1,fade=t=out:st=1.663333333:d=0.17:alpha=1,setpts=N+3,scale=360:-2"
    )
    assert composite(chain) == composite(dense)
