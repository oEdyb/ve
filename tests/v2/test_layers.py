from pathlib import Path

import pytest
from msgspec.structs import replace
from PIL import Image

from vedit import media
from vedit.v2.core.ops import parse_op
from vedit.v2.core.schema import AssetItem, Canvas, CutItem, ProjectDoc, Refused, SourceTrack, Tracks
from vedit.v2.core.timeline import compile_timeline
from vedit.v2.render import render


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
