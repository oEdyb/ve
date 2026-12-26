import base64
import contextlib
import os
import shutil
import signal
import subprocess
import sys
import time
from io import BytesIO

import pytest
from PIL import Image

from vedit import media
from vedit.v2.tools import _animation, _cdp
from vedit.v2.tools._cdp import Page, chrome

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
    "descriptor": f"<script>const v=Object.getOwnPropertyDescriptor(window,{NAME}).value.audio[0];{PAINT}</script>",
    "descriptor-signal": f"<script>const v=Object.getOwnPropertyDescriptor(window,'__ve'+'Signal').value(0).audio;{PAINT}</script>",
    "all-descriptors": f"<script>const v=Object.getOwnPropertyDescriptors(window)[{NAME}].value.audio[0];{PAINT}</script>",
    "copied-window": f"<script>const v=Object.assign({{}},window)[{NAME}].audio[0];{PAINT}</script>",
    "cloned": f"<script>let v=0;try{{v=structuredClone(window[{NAME}]).audio[0]}}catch{{}};{PAINT}</script>",
    "posted": f"<script>let v=0;const c=new MessageChannel();c.port2.onmessage=e=>{{v=e.data.audio[0];{PAINT}}};try{{c.port1.postMessage(window[{NAME}])}}catch{{}}</script>",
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


@pytest.mark.parametrize("reads", [False, True])
def test_capture_frames_are_removed_once_the_plate_is_made(tmp_path, reads):
    # A page that reads the signals at its last frame first fills a whole discarded capture.
    page = tmp_path / "pages" / "a.html"
    page.parent.mkdir()
    page.write_text("<script>" + READS["last-frame"].removeprefix("<script>") if reads else "<body>")
    out = tmp_path / "out"
    out.mkdir()
    calls = []
    _animation.animate(page, out / "plate.mkv", W, H, 0.3, 10, lambda: calls.append(1) or dict(audio=[1.0], bucket_s=0.5))
    assert (len(calls), sorted(p.name for p in out.iterdir())) == (int(reads), ["plate.mkv"])


# What these pages see is the same with or without signals, so they need none.
SAME = {
    "feature-test": f"const v=typeof self[{NAME}]=='object'&&typeof self['__ve'+'Signal']=='function'?1:0;",
    "listed": f"const v=Object.keys(window).includes({NAME})&&Object.getOwnPropertyDescriptor(window,{NAME}).writable?1:0;",
    "source": "const v=window['__ve'+'Signal'].toString().includes('bucket_s')?1:0;",
}


@pytest.mark.parametrize("name", SAME)
def test_pages_that_only_look_at_the_names_need_no_signals(tmp_path, name):
    page = tmp_path / "a.html"
    page.write_text(f"<style>*{{margin:0}}</style><body><script>{SAME[name]}{PAINT}</script>")
    plate = tmp_path / "plate.mkv"
    _animation.animate(page, plate, W, H, 0.2, 10, lambda: pytest.fail("computed signals"))
    assert pixels(plate) == ["ff0000ff"] * 2


def test_a_page_that_throws_gets_signals(tmp_path):
    # A probe cannot tell an exception it caused from any other, so every exception falls back to the real values.
    page = tmp_path / "a.html"
    page.write_text("<style>*{margin:0}</style><body><script>try{null.x}catch{};document.body.style.background='#f00'</script>")
    calls = []
    _animation.animate(page, tmp_path / "plate.mkv", W, H, 0.2, 10, lambda: calls.append(1) or {})
    assert calls == [1] and pixels(tmp_path / "plate.mkv") == ["ff0000ff"] * 2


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


@pytest.mark.parametrize(
    ("colors", "copied", "stored"),
    [
        (["#f00", "#f00", "#00f"], True, b"png,rgb24"),
        (["transparent", "#f008", "transparent"], True, b"png,rgba"),
        (["#f00", "transparent"], False, b"png,rgba"),
    ],
    ids=["opaque", "alpha", "mixed"],
)
def test_matching_screenshots_are_copied(tmp_path, monkeypatch, colors, copied, stored):
    real, calls = media.run, []
    # Only the muxing ffmpeg counts. A cold setpriv check also goes through media.run.
    monkeypatch.setattr(media, "run", lambda args, **kw: (str(args[0]) == "ffmpeg" and calls.append(args)) or real(args, **kw))
    plate = tmp_path / "plate.mkv"
    _animation.animate(solid(tmp_path / "a.html", colors), plate, W, H, len(colors) / 10, 10, dict)
    assert [("copy" in args) for args in calls] == [copied]
    info = real(["ffprobe", "-v", "error", "-show_entries", "stream=codec_name,pix_fmt", "-of", "csv=p=0", plate]).stdout
    assert info.split() == [stored]
    known = {"transparent": "00000000", "#f00": "ff0000ff", "#f008": "ff000088", "#00f": "0000ffff"}
    assert pixels(plate) == [known[c] for c in colors]


@pytest.mark.parametrize("alpha", [1, 0.5])
def test_stored_frames_keep_every_pixel_in_less_space(tmp_path, monkeypatch, alpha):
    real, shots = Page.call, []

    def call(self, method, *args, **kw):
        result = real(self, method, *args, **kw)
        if method == "Page.captureScreenshot":
            shots.append(base64.b64decode(result["data"]))
        return result

    monkeypatch.setattr(Page, "call", call)
    page = tmp_path / "a.html"
    page.write_text(f"""<style>*{{margin:0}}</style><canvas width={W} height={H}></canvas><script>
    const g=document.querySelector('canvas').getContext('2d');
    window.__veFrame=i=>{{for(let x=0;x<{W};x++)for(let y=0;y<{H};y++){{
      g.clearRect(x,y,1,1);g.fillStyle=`rgba(${{(x*7+i*40)%256}},${{y*2}},${{(x*y)%256}},{alpha})`;g.fillRect(x,y,1,1)}}}};
    </script>""")
    plate = tmp_path / "plate.mkv"
    _animation.animate(page, plate, W, H, 0.3, 10, dict)
    raw = media.run(["ffmpeg", "-v", "error", "-i", plate, "-pix_fmt", "rgba", "-f", "rawvideo", "-"]).stdout
    assert raw == b"".join(Image.open(BytesIO(shot)).convert("RGBA").tobytes() for shot in shots)
    packets = media.run(["ffprobe", "-v", "error", "-show_entries", "packet=size", "-of", "csv=p=0", plate]).stdout.split()
    assert len(packets) == len(shots) == 3
    assert sum(map(int, packets)) < 0.8 * sum(map(len, shots))
    assert _animation.deflate(b"\x89PNG\r\n\x1a\nnot a png") == b"\x89PNG\r\n\x1a\nnot a png"


def test_css_animation_starts_at_its_first_frame(tmp_path):
    # The compositor sometimes showed the first frame of a transform animation from before the seek.
    page = tmp_path / "a.html"
    page.write_text(
        "<style>*{margin:0}div{position:absolute;inset:0;background:#f00;animation:a 2s linear}"
        "@keyframes a{from{transform:translateX(-100%)}}</style><div></div>"
    )
    for k in range(8):
        plate = tmp_path / f"plate{k}.mkv"
        _animation.animate(page, plate, W, H, 0.1, 10, dict)
        assert pixels(plate)[0] == "00000000", k


SLIDE = "[{transform:'translateX(-100%)'},{transform:'none'}],2000"
# All three start inside the page's own frame function, after the seek of the animations already on the page.
STARTED = {
    "css-class": ("d.className='go'", ["00000000", "ff0000ff"]),
    "script": (f"window.a??=d.animate({SLIDE})", ["00000000", "ff0000ff"]),
    # A page that pauses its animation and sets the time itself keeps that time.
    "own-clock": (f"const a=d.animate({SLIDE});a.pause();a.currentTime=i?0:2000", ["ff0000ff", "00000000"]),
}


@pytest.mark.parametrize("name", STARTED)
def test_animation_started_by_the_frame_function_is_seeked(tmp_path, name):
    start, expected = STARTED[name]
    page = tmp_path / "a.html"
    page.write_text(
        "<style>*{margin:0}div{position:absolute;inset:0;background:#f00}.go{animation:a 100ms linear}"
        "@keyframes a{from{transform:translateX(-100%)}}</style><div></div>"
        f"<script>const d=document.querySelector('div');window.__veFrame=i=>{{{start}}}</script>"
    )
    plate = tmp_path / "plate.mkv"
    _animation.animate(page, plate, W, H, 4, 0.5, dict)
    assert pixels(plate) == expected


def test_motion_is_there_without_audio(tmp_path):
    # A silent screen recording has motion but no audio levels.
    page = tmp_path / "a.html"
    page.write_text(f"<style>*{{margin:0}}</style><body><script>window.__veSeek=t=>{{const v=__veSignal(t).motion;{PAINT}}}</script>")
    plate = tmp_path / "plate.mkv"
    _animation.animate(page, plate, W, H, 0.3, 10, lambda: dict(audio=[], motion=[1.0], bucket_s=0.5))
    assert pixels(plate) == ["ff0000ff"] * 3


@pytest.mark.parametrize("hook", ["__veSeek", "__veFrame"])
def test_a_hook_that_returns_an_animation_is_not_awaited_to_its_end(tmp_path, hook):
    # GSAP timelines and anime.js animations are thenables that settle only when they finish. A paused one never does.
    page = tmp_path / "a.html"
    page.write_text(f"""<style>*{{margin:0}}</style><body><script>
    const timeline = {{then() {{}}, seek(t) {{ document.body.style.background = t ? '#0f0' : '#f00'; return this; }}}};
    window.{hook} = t => timeline.seek(t);
    </script>""")
    plate = tmp_path / "plate.mkv"
    _animation.animate(page, plate, W, H, 0.2, 10, dict)
    assert pixels(plate) == ["ff0000ff", "00ff00ff"]


@pytest.mark.parametrize("hook", ["__veSeek", "__veFrame"])
def test_an_async_hook_is_awaited(tmp_path, hook):
    page = tmp_path / "a.html"
    page.write_text(f"""<style>*{{margin:0}}</style><body><script>
    window.{hook} = async t => {{
      await new Promise(done => setTimeout(done, 300));
      document.body.style.background = t ? '#0f0' : '#f00';
    }};
    </script>""")
    plate = tmp_path / "plate.mkv"
    _animation.animate(page, plate, W, H, 0.2, 10, dict)
    assert pixels(plate) == ["ff0000ff", "00ff00ff"]


@pytest.mark.parametrize("hook", ["__veSeek", "__veFrame"])
def test_a_promise_from_another_frame_is_awaited(tmp_path, hook):
    # Each frame has its own Promise class, so instanceof does not recognise this one.
    page = tmp_path / "a.html"
    page.write_text(f"""<style>*{{margin:0}}iframe{{display:none}}</style><body><script>
    const other = document.body.appendChild(document.createElement('iframe')).contentWindow;
    window.{hook} = t => new other.Promise(done => setTimeout(() => {{
      document.body.style.background = t ? '#0f0' : '#f00';
      done();
    }}, 300));
    </script>""")
    plate = tmp_path / "plate.mkv"
    _animation.animate(page, plate, W, H, 0.2, 10, dict)
    assert pixels(plate) == ["ff0000ff", "00ff00ff"]


@pytest.mark.parametrize("added", [False, True], ids=["in-page", "added-by-hook"])
def test_svg_animations_follow_the_plate_clock(tmp_path, added):
    # SMIL animations run on the SVG document's own clock, which getAnimations() does not list.
    svg = "<svg width=160 height=90><rect width=16 height=90 fill=red><animate attributeName=x from=0 to=144 dur=1s fill=freeze /></rect></svg>"
    page = tmp_path / "a.html"
    body = f"<script>window.__veFrame=i=>{{if(!i)document.body.innerHTML='{svg}'}}</script>" if added else svg
    page.write_text(f"<style>*{{margin:0}}</style><body>{body}")
    plate = tmp_path / "plate.mkv"
    _animation.animate(page, plate, W, H, 1, 4, dict)
    raw = media.run(["ffmpeg", "-v", "error", "-i", plate, "-pix_fmt", "rgba", "-f", "rawvideo", "-"]).stdout
    left = [next(x for x in range(W) if raw[(f * W * H + 45 * W + x) * 4 + 3]) for f in range(4)]
    assert left == [0, 36, 72, 108]


SVG = "<svg width=160 height=90><rect width=16 height=90 fill=red><animate attributeName=x from=0 to=144 dur=1s fill=freeze /></rect></svg>"
# The page's own clock for an SVG, at load or from a hook. x is 144 px per second.
SVG_CLOCKS = {
    "unknown-element": ("<script>document.body.append(document.createElement('svg'))</script>" + SVG, [0, 36, 72, 108]),
    "paused-at-load": (SVG + "<script>const s=document.querySelector('svg');s.pauseAnimations();s.setCurrentTime(0.5)</script>", [72] * 4),
    "paused-by-hook": (
        SVG
        + "<script>window.__veFrame=i=>{if(!i){const s=document.querySelector('svg');s.pauseAnimations();s.setCurrentTime(0.75)}}</script>",
        [108] * 4,
    ),
    "hook-sets-time": (
        SVG + "<script>window.__veFrame=i=>{if(i==1)document.querySelector('svg').setCurrentTime(0.5)}</script>",
        [0, 72, 72, 72],
    ),
    "added-paused": (
        "<script>window.__veFrame=i=>{if(i==1){document.body.innerHTML='"
        + SVG
        + "';const s=document.querySelector('svg');s.pauseAnimations();s.setCurrentTime(0.25)}}</script>",
        [None, 36, 36, 36],
    ),
    # A hook that sets a clock running again hands it back to the plate.
    "unpaused-after-load": (
        SVG
        + "<script>const s=document.querySelector('svg');s.pauseAnimations();s.setCurrentTime(0.5);"
        + "window.__veFrame=i=>{if(i==1)s.unpauseAnimations()}</script>",
        [72, 36, 72, 108],
    ),
    "unpaused-by-hook": (
        SVG + "<script>window.__veFrame=i=>{if(i==1)document.querySelector('svg').unpauseAnimations()}</script>",
        [0, 36, 72, 108],
    ),
}


@pytest.mark.parametrize("name", SVG_CLOCKS)
def test_svg_clocks_the_page_sets_are_kept(tmp_path, name):
    body, expected = SVG_CLOCKS[name]
    page = tmp_path / "a.html"
    page.write_text(f"<style>*{{margin:0}}</style><body>{body}")
    plate = tmp_path / "plate.mkv"
    _animation.animate(page, plate, W, H, 1, 4, dict)
    raw = media.run(["ffmpeg", "-v", "error", "-i", plate, "-pix_fmt", "rgba", "-f", "rawvideo", "-"]).stdout
    left = [next((x for x in range(W) if raw[(f * W * H + 45 * W + x) * 4 + 3]), None) for f in range(4)]
    assert left == expected


def group_is_gone(pgid):
    for _ in range(100):
        try:
            os.killpg(pgid, 0)
        except ProcessLookupError:
            return True
        time.sleep(0.05)
    return False


def test_chrome_closes_without_waiting_out_an_ignored_signal(tmp_path, monkeypatch):
    real, sent = os.killpg, []
    monkeypatch.setattr(os, "killpg", lambda pgid, sig: sent.append((pgid, sig)) or real(pgid, sig))
    with chrome(tmp_path, W, H):
        pass
    monkeypatch.undo()
    assert [sig for _, sig in sent] == [signal.SIGKILL]
    assert group_is_gone(sent[0][0])


def test_chrome_crash_fails_the_plate_and_cleans_up(tmp_path, monkeypatch):
    real, groups = media.spawn, []

    def spawn(*args, **kw):
        proc = real(*args, **kw)
        groups.append(proc.pid)
        return proc

    monkeypatch.setattr(media, "spawn", spawn)
    evaluate = Page.call

    def call(self, method, *args, **kw):
        if method == "Page.captureScreenshot":
            os.killpg(groups[0], signal.SIGKILL)
        return evaluate(self, method, *args, **kw)

    monkeypatch.setattr(Page, "call", call)
    with pytest.raises(OSError):
        _animation.animate(solid(tmp_path / "a.html", ["#f00"]), tmp_path / "plate.mkv", W, H, 0.1, 10, dict)
    assert len(groups) == 1 and group_is_gone(groups[0])
    assert not (tmp_path / "plate.mkv").exists()


def test_sigterm_during_capture_leaves_nothing_behind(project):
    solid(project / "a.html", ["#f00"])
    ve = [sys.executable, "-c", "import sys; from vedit.v2.cli import main; sys.exit(main())"]
    proc = subprocess.Popen([*ve, "run", "html", "file=a.html", "target=0s", "dur=30s", "fps=60"], cwd=project, stdout=subprocess.DEVNULL)
    try:
        assets = project / ".ve/assets"
        deadline = time.monotonic() + 60
        while not any(assets.glob("tmp*/tmp*/000003.png")):
            assert proc.poll() is None and time.monotonic() < deadline
            time.sleep(0.05)
        listing = subprocess.run(["ps", "-eo", "pid=,ppid="], capture_output=True, text=True).stdout
        chromes = [int(pid) for pid, parent in map(str.split, listing.splitlines()) if int(parent) == proc.pid]
        proc.terminate()
        assert proc.wait(timeout=30) == 128 + signal.SIGTERM
    finally:
        proc.kill()
        proc.wait()
    assert len(chromes) == 1 and group_is_gone(chromes[0])
    assert not any(assets.iterdir())


def children(pid):
    listing = subprocess.run(["ps", "-eo", "pid=,ppid="], capture_output=True, text=True).stdout
    return [int(child) for child, parent in map(str.split, listing.splitlines()) if int(parent) == pid]


def test_chrome_goes_when_ve_is_killed(project):
    if not _cdp.reaper():
        pytest.skip("needs setpriv with --pdeathsig")
    # SIGKILL runs no cleanup in ve, so Chrome has to notice on its own.
    solid(project / "a.html", ["#f00"])
    ve = [sys.executable, "-c", "import sys; from vedit.v2.cli import main; sys.exit(main())"]
    proc = subprocess.Popen([*ve, "run", "html", "file=a.html", "target=0s", "dur=30s", "fps=60"], cwd=project, stdout=subprocess.DEVNULL)
    chromes = []
    try:
        deadline = time.monotonic() + 60
        while not any((project / ".ve/assets").glob("tmp*/tmp*/000003.png")):
            assert proc.poll() is None and time.monotonic() < deadline
            time.sleep(0.05)
        chromes = children(proc.pid)
        proc.kill()
        proc.wait()
        assert len(chromes) == 1 and group_is_gone(chromes[0])
    finally:
        # Only this test's ve and the Chrome it started.
        if proc.poll() is None:
            with contextlib.suppress(Exception):
                chromes = chromes or children(proc.pid)
            proc.kill()
        proc.wait()
        for pgid in chromes:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(pgid, signal.SIGKILL)


@pytest.mark.parametrize(
    "setpriv",
    [
        None,
        "#!/bin/sh\necho \"setpriv: unrecognized option '--pdeathsig'\" >&2\nexit 1\n",
        # A broken setpriv can exit like a tool that was stopped. Nobody stopped it, so the plate goes on without it.
        "#!/bin/sh\nexit 126\n",
        "#!/bin/sh\nexit 127\n",
        "#!/bin/sh\nexit 255\n",
    ],
    ids=["absent", "without-pdeathsig", "exit-126", "exit-127", "exit-255"],
)
def test_capture_works_without_a_usable_setpriv(tmp_path, monkeypatch, request, setpriv):
    if setpriv:
        tools = tmp_path / "bin"
        tools.mkdir()
        (tools / "setpriv").write_text(setpriv)
        (tools / "setpriv").chmod(0o755)
        monkeypatch.setenv("PATH", os.pathsep.join(filter(None, [str(tools), os.environ.get("PATH")])))
    else:
        which = shutil.which
        monkeypatch.setattr(shutil, "which", lambda name, *a, **kw: None if name == "setpriv" else which(name, *a, **kw))
    _cdp.reaper.cache_clear()
    request.addfinalizer(_cdp.reaper.cache_clear)
    plate = tmp_path / "plate.mkv"
    _animation.animate(solid(tmp_path / "a.html", ["#f00"]), plate, W, H, 0.1, 10, dict)
    assert pixels(plate) == ["ff0000ff"]
    assert _cdp.reaper() == ()


def setpriv_on_path(tmp_path, monkeypatch, request, script):
    tools = tmp_path / "bin"
    tools.mkdir()
    (tools / "setpriv").write_text(script)
    (tools / "setpriv").chmod(0o755)
    monkeypatch.setenv("PATH", os.pathsep.join(filter(None, [str(tools), os.environ.get("PATH")])))
    _cdp.reaper.cache_clear()
    request.addfinalizer(_cdp.reaper.cache_clear)
    return tools / "setpriv"


@pytest.mark.parametrize("how", ["signal", "owner"])
def test_a_cancelled_setpriv_check_is_not_remembered(tmp_path, monkeypatch, request, how):
    # Cancelling says nothing about setpriv, so the plate stops and the next one asks again.
    setpriv = setpriv_on_path(tmp_path, monkeypatch, request, "#!/bin/sh\nkill -TERM $$\n")
    owner = media.Owner()
    if how == "owner":
        setpriv.write_text("#!/bin/sh\nexit 0\n")
        owner.cancel()
    with owner.owns(), pytest.raises(media.ToolStopped):
        _cdp.reaper()
    setpriv.write_text("#!/bin/sh\nexit 0\n")
    assert _cdp.reaper() == ("setpriv", "--pdeathsig", "KILL")


def test_headless_capture_does_not_leave_private_sockets_in_temp(tmp_path, monkeypatch):
    from pathlib import Path
    from tempfile import TemporaryDirectory

    # Short path for Chrome's Unix socket, independent of the pytest workspace or TMPDIR length.
    with TemporaryDirectory(prefix="ve-", dir="/tmp") as tmp:
        monkeypatch.setenv("TMPDIR", tmp)
        monkeypatch.setattr(_cdp, "gettempdir", lambda: tmp)
        with chrome(tmp_path, W, H):
            assert any(Path(tmp).glob("ve-*"))
        assert list(Path(tmp).iterdir()) == []
