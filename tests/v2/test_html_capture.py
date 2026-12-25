import pytest

from vedit import media
from vedit.v2.tools import _animation

W, H = 160, 90


def pixels(plate):
    """First RGBA pixel of every frame."""
    raw = media.run(["ffmpeg", "-v", "error", "-i", plate, "-pix_fmt", "rgba", "-f", "rawvideo", "-"]).stdout
    return [raw[i : i + 4].hex() for i in range(0, len(raw), W * H * 4)]


def solid(path, frames):
    """A page that fills frame i with frames[i], a CSS color."""
    path.write_text(f"""<style>*{{margin:0}}div{{position:absolute;inset:0}}</style><div></div><script>
    const colors={list(frames)};
    window.__veFrame=i=>document.querySelector('div').style.background=colors[i];
    </script>""")
    return path


@pytest.mark.parametrize(
    "colors",
    [
        ["transparent", "#f00", "#f00", "#f00", "#0f0", "transparent"],
        ["#f00", "#f00", "transparent", "transparent", "#00f", "#00f"],
        ["#f00", "transparent"] * 3,
    ],
    ids=["fade-in-and-out", "held-both", "alternating"],
)
def test_opaque_and_transparent_frames_mix(tmp_path, colors):
    # Chrome writes a fully opaque screenshot as RGB and any other as RGBA.
    plate = tmp_path / "plate.mkv"
    _animation.animate(solid(tmp_path / "a.html", colors), plate, W, H, len(colors) / 10, 10)
    known = {"transparent": "00000000", "#f00": "ff0000ff", "#0f0": "00ff00ff", "#00f": "0000ffff"}
    assert pixels(plate) == [known[c] for c in colors]
    info = media.run(["ffprobe", "-v", "error", "-show_entries", "stream=codec_name,pix_fmt", "-of", "csv=p=0", plate]).stdout
    assert info.split() == [b"png,rgba"]
