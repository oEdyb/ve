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
    _animation.animate(solid(tmp_path / "a.html", colors), plate, W, H, len(colors) / 10, 10, dict)
    known = {"transparent": "00000000", "#f00": "ff0000ff", "#0f0": "00ff00ff", "#00f": "0000ffff"}
    assert pixels(plate) == [known[c] for c in colors]
    info = media.run(["ffprobe", "-v", "error", "-show_entries", "stream=codec_name,pix_fmt", "-of", "csv=p=0", plate]).stdout
    assert info.split() == [b"png,rgba"]


PAINT = "document.body.style.background=v>.5?'#f00':'#00f'"
NAME = "['__ve','Context'].join('')"
# Each page paints red only when it sees the real audio level. None spells out the name, so only the probe can catch them.
READS = {
    "computed": f"<script>window.__veFrame=()=>{{const v=window[{NAME}].audio[0];{PAINT}}}</script>",
    "computed-signal": f"<script>window.__veSeek=t=>{{const v=window['__ve'+'Signal'](t).audio;{PAINT}}}</script>",
    "external": "<script src=lib.js></script>",
    "external-late": "<script>window.__veFrame=i=>{if(i==1){const s=document.createElement('script');s.src='lib.js';document.head.append(s)}}</script>",
    "module": f"<script type=module>const v=window[{NAME}].audio[0];{PAINT}</script>",
    "enumerated": f"<script>const v=Object.entries(window).find(([k])=>k.endsWith('veContext'))[1].audio[0];{PAINT}</script>",
    "feature-test": f"<script>const v=typeof self[{NAME}]=='object'?1:0;{PAINT}</script>",
    "swallowed-error": f"<script>let v=0;try{{v=window[{NAME}].audio[0]}}catch{{}};{PAINT}</script>",
    "endless-loop": f"<script>const c=window[{NAME}];while(!c?.audio);const v=c.audio[0];{PAINT}</script>",
    "iframe": f"<script>const f=document.createElement('iframe');document.body.append(f);const v=f.contentWindow[{NAME}].audio[0];{PAINT}</script>",
    "last-frame": f"<script>window.__veFrame=i=>{{if(i==2){{const v=window[{NAME}].audio[0];{PAINT}}}}}</script>",
}


@pytest.mark.parametrize("name", READS)
def test_indirect_signal_reads_are_noticed(tmp_path, name):
    (tmp_path / "lib.js").write_text(f"{{const v=window.__veContext.audio[0];{PAINT}}}")
    page = tmp_path / "a.html"
    page.write_text(f"<style>*{{margin:0}}iframe{{display:none}}</style><body>{READS[name]}")
    calls = []

    def context():
        calls.append(1)
        return dict(audio=[1.0], motion=[0.0], bucket_s=0.5)

    plate = tmp_path / "plate.mkv"
    data = _animation.animate(page, plate, W, H, 0.3, 10, context)
    assert (len(calls), data["total_frames"], pixels(plate)[-1]) == (1, 3, "ff0000ff")


def test_pages_that_only_write_the_names_need_no_signals(tmp_path):
    page = tmp_path / "a.html"
    page.write_text("""<style>*{margin:0}</style><body><script>
    const key = '__ve' + 'Context', leaked = Object.keys(window).includes('__ve' + 'Read');
    window[key] = {mine: 1};
    document.body.style.background = window[key].mine && !leaked ? '#0f0' : '#f00';
    </script>""")
    plate = tmp_path / "plate.mkv"
    _animation.animate(page, plate, W, H, 0.2, 10, lambda: pytest.fail("computed signals"))
    assert pixels(plate) == ["00ff00ff"] * 2
