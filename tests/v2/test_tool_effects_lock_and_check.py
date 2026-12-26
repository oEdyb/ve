"""Declared tool effects, `ve run NAME --help`, edits landing while a tool runs, and the parallel final check."""

import argparse
import json
import shlex
import subprocess
import sys
import threading
import time

import pytest

from vedit import media
from vedit.v2 import cli
from vedit.v2.arguments import build_parser
from vedit.v2.core.ops import apply_ops, parse_op
from vedit.v2.core.schema import CommitInfo, ProjectDoc, Refused, SourceTrack
from vedit.v2.store import load, save

TRUST = "--trust-project-tools"
BUILTIN = {
    "analyze": ["index", "artifacts"],
    "cursor-zoom": ["timeline"],
    "sfx": [],
    "cutout": ["assets"],
    "html": ["assets", "timeline"],
    "tighten": ["timeline"],
    "match-voice": ["timeline"],
    "music-bed": ["timeline"],
}


@pytest.fixture
def root(tmp_path, monkeypatch):
    # Personal plugins must not change these results.
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    path = tmp_path / "project"
    path.mkdir()
    doc = ProjectDoc(state="ingested", sources={"c0": SourceTrack("c0", "screen", "test.mp4", duration_s=10)})
    doc = apply_ops(doc, [parse_op("keep c0@0s-c0@3s"), parse_op("keep c0@3s-c0@6s")])[0]
    save(path, doc, CommitInfo("init", "2026-01-01T00:00:00Z"))
    return path


@pytest.fixture
def invoke(monkeypatch, capsys):
    def run(*args, code=0):
        monkeypatch.setattr(sys, "argv", ["ve", *map(str, args)])
        status = cli.main()
        result = json.loads(capsys.readouterr().out)
        assert status == code, result
        return result

    return run


@pytest.fixture
def ve(root, invoke):
    return lambda *args, code=0: invoke("-C", root, *args, code=code)


def plugin(root, name, result="Result({})", spec="", before=""):
    folder = root / ".ve/tools"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{name}.py").write_text(f"""
import time
from vedit.v2.core.schema import AssetItem, Op
from vedit.v2.tools.registry import ParamSpec, Result, ToolSpec

print("loading a noisy plugin")

def run(ctx, params):
    {before or "pass"}
    return {result}

TOOL = ToolSpec("{name}", "A test tool", {{"size": ParamSpec("How big", True), "tint": ParamSpec("Which color")}}, run{spec})
""")


# Effects


def test_tools_lists_effects(ve, root):
    plugin(root, "legacy")
    plugin(root, "typo", spec=', effects=("timelines",)')
    plugin(root, "bare", spec=', effects="assets"')
    result = ve("tools", TRUST)
    effects = {t["name"]: t["effects"] for t in result["data"]["tools"]}
    assert {name: effects[name] for name in BUILTIN} == BUILTIN
    assert effects["legacy"] == "unknown" and not {"typo", "bare"} & effects.keys()
    broken = [f for f in result["findings"] if f["code"] == "BROKEN_TOOL"]
    assert len(broken) == 2 and all("Invalid effects" in f["msg"] for f in broken)


OUTPUTS = {
    "timeline": 'Result({}, (Op("zoom", ("k2", "2")),))',
    "index": 'Result({}, (Op("index", ("c0", "missing.json")),))',
    "assets": 'Result({}, assets={"pic": AssetItem("pic.png", "image", "abc")})',
    "artifacts": 'Result({}, artifacts={"report": "report.json"})',
}


@pytest.mark.parametrize("effect", OUTPUTS)
def test_undeclared_effects_are_refused(ve, root, effect):
    others = tuple(name for name in OUTPUTS if name != effect)
    plugin(root, "liar", OUTPUTS[effect], f", effects={others!r}")
    before = (root / "ve.json").read_bytes()
    for flags in ((), ("--dry",)):
        assert ve("run", "liar", "size=1", TRUST, *flags, code=2)["error"] == f"liar returned undeclared effects: {effect}"
    assert (root / "ve.json").read_bytes() == before


@pytest.mark.parametrize("effect", ["timeline", "assets", "artifacts"])
def test_declared_and_legacy_effects_are_accepted(ve, root, effect):
    plugin(root, "honest", OUTPUTS[effect], f", effects=({effect!r},)")
    assert ve("run", "honest", "size=1", TRUST)["rev"] == (1 if effect == "artifacts" else 2)
    ve("undo") if effect != "artifacts" else None
    plugin(root, "legacy", OUTPUTS[effect])
    assert ve("run", "legacy", "size=1", TRUST)["ok"]


def test_checks_cannot_mutate_even_when_declared(ve, root):
    plugin(root, "bad_check", OUTPUTS["timeline"], ', kind="check", effects=("timeline",)')
    tools = ve("tools", TRUST)
    assert "bad_check" not in {t["name"] for t in tools["data"]["tools"]}
    assert any(f["code"] == "BROKEN_TOOL" and "Checks cannot declare mutating effects" in f["msg"] for f in tools["findings"])
    plugin(root, "audit", OUTPUTS["timeline"], ', kind="check"')
    assert ve("run", "audit", "size=1", TRUST, code=2)["error"] == "Checks cannot mutate projects"


def test_promote_requires_index_and_assets_effects(ve, root):
    ve("do", "version try1")
    ve("do", "--alt", "try1", "text k1 Alt")
    plugin(root, "promoter", 'Result({}, (Op("promote", ("try1",)),))', ', effects=("timeline",)')
    res = ve("run", "promoter", "size=1", TRUST, code=2)
    assert res["error"] == "promoter returned undeclared effects: assets, index"


def test_tool_param_hint_preserves_project_dir_with_trust(ve, root, monkeypatch):
    plugin(root, "needs", "Result({})")
    monkeypatch.chdir(root.parent)
    res = ve("run", "needs", TRUST, code=2)
    assert f"-C {root}" in res["fix"] and "--trust-project-tools" in res["fix"]


# Help


@pytest.mark.parametrize(
    "args",
    [
        ("run", "html", "--help"),
        ("run", "html", "-h"),
        ("run", "--help", "html"),
        ("run", "--dry", "-m", "tools", "--by", "bot", "--scope", "k1", "--rev", "3", "html", "file=a.html", "--help"),
    ],
)
def test_run_help_describes_the_tool(invoke, tmp_path, monkeypatch, args):
    monkeypatch.chdir(tmp_path)  # Help needs no project.
    text = invoke(*args)["data"]["help"]
    assert "usage: ve run html file=VALUE target=VALUE [dur=VALUE] [fps=VALUE] [depth=VALUE]" in text
    assert "Rasterize static or animated HTML" in text and "effects: assets, timeline\n" in text
    rows = {line.split("=VALUE")[0].strip(): line for line in text.splitlines() if line.startswith("  ")}
    assert list(rows) == ["file", "target", "dur", "fps", "depth"]
    assert rows["file"].endswith("HTML path (required)") and rows["depth"].endswith("front or behind")


def test_run_help_finds_project_tools(invoke, root):
    plugin(root, "legacy")
    for args in (("-C", root, "run", "legacy", TRUST, "--help"), ("run", TRUST, "legacy", "-C", root, "-h")):
        text = invoke(*args)["data"]["help"]
        assert "effects: unknown" in text and "size=VALUE  How big (required)" in text and "[tint=VALUE]" in text
    assert invoke("-C", root, "run", "legacy", "--help", code=2)["error"] == "Unknown tool"


def test_other_help_is_unchanged(invoke):
    assert "--trust-project-tools" in invoke("run", "--help")["data"]["help"]
    assert invoke("run", "html", "--help", "--by")["data"]["help"].startswith("usage: ve run [-h]")
    assert invoke("do", "--help")["data"]["help"].startswith("usage: ve do")
    assert "none (read-only)" in invoke("run", "sfx", "--help")["data"]["help"]


def test_invalid_parameters_name_the_valid_ones(ve, root):
    for pair in ("files=a.html", "file", "file="):
        result = ve("run", "html", pair, code=2)
        assert result["error"].endswith("Valid parameters: file, target, dur, fps, depth") and result["fix"] == "ve run html --help"
    assert ve("run", "html", "file=a.html", code=2) == dict(
        ok=False, code="REFUSED", error="Missing required parameter target", fix="ve run html --help"
    )
    # The hint must work as printed.
    plugin(root, "legacy")
    fix = ve("run", "legacy", "sizes=1", TRUST, code=2)["fix"]
    assert "size=VALUE" in ve(*fix.split()[1:])["data"]["help"]


# Edits while a tool runs


class Slow:
    """`ve run slow` in its own process, stopped inside the tool until finish()."""

    def __init__(self, root, *flags):
        self.root = root
        self.proc = self.spawn(*flags)
        self.wait_for(1)

    def spawn(self, *flags):
        command = [sys.executable, "-m", "vedit.v2.cli", "run", "slow", "size=1", TRUST, *flags]
        return subprocess.Popen(command, cwd=self.root, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)

    def started(self):
        return (self.root / "started").read_text().count("x") if (self.root / "started").exists() else 0

    def wait_for(self, runs):
        deadline = time.monotonic() + 30
        while self.started() < runs:
            assert time.monotonic() < deadline and self.proc.poll() is None, "The tool never started"
            time.sleep(0.01)

    def edit(self, *args):
        """Another agent's command. Fails instead of hanging when the tool holds the edit lock."""
        command = [sys.executable, "-m", "vedit.v2.cli", *args]
        result = json.loads(subprocess.run(command, cwd=self.root, stdout=subprocess.PIPE, timeout=20).stdout)
        assert result["ok"] and self.proc.poll() is None, result
        return result

    def finish(self):
        (self.root / "go").touch()
        return json.loads(self.proc.communicate(timeout=30)[0])


@pytest.fixture
def slow(root):
    running = []

    def start(op, *flags):
        wait = """with open("started", "a") as f:
        f.write("x")
    while not (ctx.root / "go").exists():
        time.sleep(0.01)"""
        plugin(root, "slow", f'Result({{"read": ctx.doc.rev}}, (Op({op[0]!r}, {op[1:]!r}),))', ', effects=("timeline",)', wait)
        running.append(Slow(root, *flags))
        return running[-1]

    yield start
    for run in running:
        run.proc.kill()
        run.proc.communicate()


def test_edits_land_while_a_tool_runs(slow, root):
    run = slow(("zoom", "k2", "2"))
    assert run.edit("do", "text k1 hello")["rev"] == 2
    assert run.edit("do", "text k2 world")["rev"] == 3
    result = run.finish()
    assert result["ok"] and result["rev"] == 4 and result["data"]["merged_from"] == 1
    doc = load(root)
    assert [o.args for o in doc.tracks.texts] == [("k1", "hello"), ("k2", "world")]
    assert [o.args for o in doc.tracks.zooms] == [("k2", "2")]
    assert doc.commit.kind == "run" and doc.commit.tool == "slow" and doc.commit.merged_from == 1


def test_quiet_run_is_not_a_merge(slow, root):
    result = slow(("zoom", "k2", "2")).finish()
    assert result["rev"] == 2 and "merged_from" not in result["data"] and load(root).commit.merged_from is None


@pytest.mark.parametrize("edit", ["text f100 theirs", "drop k1"])
def test_overlapping_edit_conflicts(slow, root, edit):
    run = slow(("text", "k2", "ours"))
    run.edit("do", edit)
    before = (root / "ve.json").read_bytes()
    result = run.finish()
    assert not result["ok"] and result["code"] == "CONFLICT" and result["error"].startswith("Project changed while the tool ran: ")
    assert (root / "ve.json").read_bytes() == before and not (root / ".ve/history/r3.json").exists()
    # The project is intact and the lock is free, so the suggested rerun works.
    rerun = json.loads(run.spawn().communicate(timeout=30)[0])
    if edit.startswith("drop"):
        assert rerun["ok"] and rerun["rev"] == 3
    assert load(root).rev == (3 if rerun["ok"] else 2)


def test_pinned_revision_stays_strict(slow, root):
    run = slow(("zoom", "k2", "2"), "--rev", "1")
    run.edit("do", "text k1 hello")
    result = run.finish()
    assert result["code"] == "REFUSED" and result["error"] == "Stale revision" and load(root).rev == 2


def test_explicit_merge_lands_beside_a_later_edit(slow, root, ve):
    ve("do", "text k2 theirs")
    ve("do", "zoom k1 2")
    run = slow(("remove", "t1"), "--rev", "2", "--merge", "--by", "bot")
    run.edit("do", "text k1 more")
    result = run.finish()
    assert result["ok"] and result["data"]["merged_from"] == 2 and load(root).commit.by == "bot"
    assert [o.args for o in load(root).tracks.texts] == [("k1", "more")]


def test_explicit_merge_conflicts_with_an_edit_undone_since(slow, root, ve):
    ve("do", "text k2 first")
    ve("do", "remove t1")
    # The tool read r3, where t1 is gone. At commit t1 is back, exactly as in r2.
    run = slow(("text", "k2", "second"), "--rev", "2", "--merge")
    run.edit("undo")
    result = run.finish()
    assert result["code"] == "CONFLICT" and load(root).rev == 4


def test_dry_run_reports_its_snapshot(slow, root):
    run = slow(("text", "k2", "ours"), "--dry")
    run.edit("do", "text k2 theirs")
    result = run.finish()
    assert result["ok"] and result["rev"] == 1 and result["data"]["would_rev"] == 2 and load(root).rev == 2


def test_runs_of_one_tool_take_turns(slow, root):
    run = slow(("zoom", "k2", "2"))
    second = run.spawn("--dry")
    with pytest.raises(subprocess.TimeoutExpired):
        second.wait(timeout=2)
    assert run.started() == 1
    # The second run starts from the first one's commit, instead of conflicting with it.
    assert run.finish()["rev"] == 2
    assert json.loads(second.communicate(timeout=30)[0])["data"]["read"] == 2


# check --final


@pytest.fixture
def rendered(project, invoke):
    out = invoke("render", "--final", "--backend", "ffmpeg")["data"]["path"]
    return out, invoke


def test_final_check_runs_both_scans_at_once(rendered, monkeypatch):
    out, ve = rendered
    lufs, peak = media.loudness(out)
    data = ve("check", "--final")["data"]
    assert data == dict(final=True, render_verified=True, frames=data["frames"], lufs=lufs, peak_dbfs=peak)
    # Each scan waits inside its own call until the other one has started.
    both = threading.Barrier(2, timeout=20)
    grid, loudness = cli.grid, media.loudness
    monkeypatch.setattr(media, "_cpus", lambda: 2)
    monkeypatch.setattr(cli, "grid", lambda *a: (both.wait(), grid(*a))[1])
    monkeypatch.setattr(media, "loudness", lambda *a: (both.wait(), loudness(*a))[1])
    assert ve("check", "--final")["data"] == data


def fail(error):
    def work(*_):
        raise error

    return work


INVALID, SILENT, CLIPPING = "Invalid rendered streams or frames", "Silent render", "Silent or clipping render"


@pytest.mark.parametrize(
    "grid, loudness, error",
    [
        (lambda *_: (1, False), fail(IndexError()), INVALID),
        (fail(Refused("bad grid", "")), lambda *_: (-99.0, 0.0), INVALID),
        (fail(media.ToolFailed("ffprobe")), fail(IndexError()), INVALID),
        (None, fail(IndexError()), SILENT),
        (None, lambda *_: (-70.0, -3.0), CLIPPING),
        (None, lambda *_: (-14.0, 0.1), CLIPPING),
    ],
)
def test_final_check_error_order(rendered, monkeypatch, grid, loudness, error):
    _, ve = rendered
    failed = threading.Event()

    def quick(*args):
        try:
            return loudness(*args)
        finally:
            failed.set()

    def late(*args):
        assert failed.wait(20)  # Loudness has already failed, and must still not win.
        return grid(*args)

    monkeypatch.setattr(media, "_cpus", lambda: 2)
    monkeypatch.setattr(media, "loudness", quick)
    if grid:
        monkeypatch.setattr(cli, "grid", late)
    result = ve("check", "--final", code=4)
    assert result == dict(ok=False, code="HARD_CHECK", error=error, fix="ve render --final" if error == INVALID else "ve listen at 0s")


def test_final_check_refuses_bad_streams_before_scanning(rendered, monkeypatch):
    _, ve = rendered
    probe = cli.probe
    monkeypatch.setattr(cli, "grid", lambda *_: pytest.fail("scanned"))
    monkeypatch.setattr(media, "loudness", lambda *_: pytest.fail("scanned"))
    for field, value in (("width", 2), ("r_frame_rate", "0/0"), ("r_frame_rate", "25/1"), ("codec_type", "data")):

        def changed(path, field=field, value=value):
            info = probe(path)
            setattr(next(s for s in info.streams if s.codec_type == "video"), field, value)
            return info

        monkeypatch.setattr(cli, "probe", changed)
        assert ve("check", "--final", code=4)["error"] == INVALID
    monkeypatch.setattr(cli, "probe", lambda path: (info := probe(path), info.streams.pop())[0])
    assert ve("check", "--final", code=4)["error"] == INVALID


def test_final_check_rechecks_output_on_probe_failure(rendered, monkeypatch):
    _, ve = rendered
    probe = cli.probe

    monkeypatch.setattr(cli, "probe", fail(media.ToolFailed("ffprobe")))
    assert ve("check", "--final", code=4)["error"] == "Unreadable render"

    def replace_before_probe(path):
        replacement = path.with_suffix(".partial")
        replacement.write_bytes(b"partial export")
        replacement.replace(path)
        return probe(path)

    monkeypatch.setattr(cli, "probe", replace_before_probe)
    assert ve("check", "--final", code=4)["error"] == "Stale or missing render"


def test_final_check_rejects_mid_scan_output_replacement(rendered, monkeypatch):
    out, ve = rendered
    real_loudness = media.loudness

    def mutate_during_scan(path):
        vals = real_loudness(path)
        p = cli.Path(path)
        p.write_bytes(p.read_bytes() + b"\x00")
        return vals

    monkeypatch.setattr(media, "loudness", mutate_during_scan)
    res = ve("check", "--final", code=4)
    assert res["error"] == "Stale or missing render"


@pytest.mark.parametrize("failure", [Refused("bad grid", ""), OSError("read failed"), subprocess.TimeoutExpired("ffprobe", 1)])
def test_final_check_blames_mid_scan_replacement_before_a_failed_scan(rendered, monkeypatch, project, failure):
    _, ve = rendered
    stale = dict(ok=False, code="HARD_CHECK", error="Stale or missing render", fix="ve render --final")
    replaced = threading.Event()
    real_loudness = media.loudness

    def mutate(path):
        vals = real_loudness(path)
        p = cli.Path(path)
        p.write_bytes(p.read_bytes() + b"\x00")
        replaced.set()
        return vals

    def broken(*_):
        # A frame scan reading a file that changes under it can fail too.
        assert replaced.wait(20)
        raise failure

    monkeypatch.setattr(media, "_cpus", lambda: 2)
    monkeypatch.setattr(media, "loudness", mutate)
    monkeypatch.setattr(cli, "grid", broken)
    assert ve("check", "--final", code=4) == stale
    # An input replaced during the scans is stale too, not invalid.
    monkeypatch.setattr(media, "loudness", real_loudness)
    ve("render", "--final", "--backend", "ffmpeg")
    source = project / "a.mp4"

    def touch_source(path):
        vals = real_loudness(path)
        source.write_bytes(source.read_bytes())
        replaced.set()
        return vals

    replaced.clear()
    monkeypatch.setattr(media, "loudness", touch_source)
    assert ve("check", "--final", code=4) == stale


def test_unlocked_tool_conflicts_on_concurrent_section_or_audio_edits(ve, root):
    ve("do", 'section intro k1 title="Initial"')
    started, resume = root / "started", root / "resume"
    wait_hook = (
        f"from pathlib import Path\n"
        f"    Path({str(started)!r}).write_text('1')\n"
        f"    while not Path({str(resume)!r}).exists(): time.sleep(0.01)"
    )
    plugin(root, "sec_tool", 'Result({}, (Op("section", ("intro", "k1", "title=Stale")),))', before=wait_hook)

    def run_bg(name):
        return subprocess.run(
            [sys.executable, "-m", "vedit.v2.cli", "-C", str(root), "run", name, "size=1", TRUST],
            capture_output=True,
            text=True,
        )

    holder: list[subprocess.CompletedProcess[str]] = []
    t = threading.Thread(target=lambda: holder.append(run_bg("sec_tool")))
    t.start()
    deadline = time.monotonic() + 15
    while not started.exists() and time.monotonic() < deadline:
        time.sleep(0.01)
    assert started.exists()
    ve("do", 'section intro k1-k2 title="Human"')
    resume.write_text("1")
    t.join(15)
    assert holder and holder[0].returncode == 2
    assert json.loads(holder[0].stdout)["code"] == "CONFLICT"
    assert load(root).sections[0].title == "Human"

    # Also test concurrent voice gain change vs unlocked audio tool (e.g. music-bed).
    started.unlink()
    resume.unlink()
    plugin(root, "bed_tool", 'Result({}, (Op("music", ("k1", "song.wav", "gain=-20dB")),))', before=wait_hook)
    holder.clear()
    t2 = threading.Thread(target=lambda: holder.append(run_bg("bed_tool")))
    t2.start()
    deadline = time.monotonic() + 15
    while not started.exists() and time.monotonic() < deadline:
        time.sleep(0.01)
    assert started.exists()
    ve("do", "audio-fx k1 gain=6dB track=microphone")
    resume.write_text("1")
    t2.join(15)
    assert holder and holder[0].returncode == 2
    assert json.loads(holder[0].stdout)["code"] == "CONFLICT"

    # Explicit --rev <snapshot> --merge must still run section and audio-track guards.
    for tool_name, concurrent_op in (
        ("sec_tool", 'section intro k1-k2 title="Human2"'),
        ("bed_tool", "audio-fx k1 gain=-6dB track=microphone"),
    ):
        started.unlink()
        resume.unlink()
        snap_rev = load(root).rev
        holder.clear()
        proc_thread = threading.Thread(
            target=lambda n=tool_name, r=snap_rev: holder.append(
                subprocess.run(
                    [sys.executable, "-m", "vedit.v2.cli", "-C", str(root), "run", n, "size=1", "--rev", str(r), "--merge", TRUST],
                    capture_output=True,
                    text=True,
                )
            )
        )
        proc_thread.start()
        deadline = time.monotonic() + 15
        while not started.exists() and time.monotonic() < deadline:
            time.sleep(0.01)
        assert started.exists()
        ve("do", concurrent_op)
        resume.write_text("1")
        proc_thread.join(15)
        assert holder and holder[0].returncode == 2
        assert json.loads(holder[0].stdout)["code"] == "CONFLICT"


def test_accept_cannot_rebase_and_music_asset_scope_is_checked(ve, root):
    rev = load(root).rev
    ve("do", "text k1 Changed")
    res = ve("do", "accept CAM_DROPPED k1", "--rev", str(rev), "--merge", code=2)
    assert res["code"] == "CONFLICT"

    song = root / "song.wav"
    song.write_bytes(b"RIFF\x24\x00\x00\x00WAVE")
    ve("do", "music k2 song.wav gain=-20dB")
    plugin(root, "swap_song", 'Result({}, assets={"song.wav": AssetItem("song.wav", "audio", "newsha")})', ', effects=("assets",)')
    scoped = ve("run", "swap_song", "size=1", "--scope", "k1", TRUST, code=2)
    assert "Out of scope: song.wav" in scoped["error"]


def test_help_reads_project_state(invoke, root):
    status = invoke("-C", root, "show", "status")
    for args in [("-C", root, "--help"), ("run", "html", "-C", root, "--help")]:
        result = invoke(*args)
        assert result["state"] == status["state"] != "empty"
        assert result["rev"] == status["rev"]
        assert result["next"] == "ve show schema"


def test_discovery_without_project(invoke, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    help_text = " ".join(invoke("--help")["data"]["help"].split())
    assert "ve show schema" in help_text and "ve tools" in help_text and "ve run NAME --help" in help_text
    # Public capability floor. Additional commands, flags, modes and tools are welcome.
    surface = {
        "init": "--preset --script --clean",
        "show": "sections beats digest index joins unused comments map status words cuts tracks findings at schema --unused --kind --source --min --search --analyze --full --span --limit --rev --quick --wait --alt",
        "review": "section --full --pack --limit --alt",
        "comment": "add reply resolve reopen",
        "comment add": "--by --xy --alt --rev",
        "comment reply": "--by --if-version",
        "comment resolve": "--by --if-version",
        "comment reopen": "--by --if-version",
        "do": "--msg --dry --by --scope --rev --merge --alt",
        "log": "--limit --before --by --alt",
        "undo": "--to --by --msg",
        "tools": "--trust-project-tools --search --offset",
        "run": "--msg --dry --by --scope --rev --merge --alt --trust-project-tools",
        "look": "source storyboard join at strip span clip wave compare --at --span --count --alt",
        "listen": "join joins at --variants --alt --track",
        "check": "--final --audio --alt",
        "play": "--port --alt",
        "render": "--proxy --final --span --codec --backend --out --alt",
        "export": "otio --out --alt",
        "cache": "status gc verify --max-gb",
    }
    parser = build_parser()
    for command, capabilities in surface.items():
        assert command.split()[0] in help_text
        sub = parser
        for word in command.split():
            sub = next(a for a in sub._actions if isinstance(a, argparse._SubParsersAction)).choices[word]
        tokens = {flag for action in sub._actions for flag in action.option_strings}
        for action in sub._actions:
            tokens.update(action.choices or ())
        usage = invoke(*command.split(), "--help")["data"]["help"]
        assert all(token in usage for token in capabilities.split())
        assert not (set(capabilities.split()) | {"-C", "--project"}) - tokens, command
    schema = invoke("show", "schema")
    assert not schema["findings"] and not (tmp_path / "ve.json").exists()
    ops = "index section beat words keep skip air mute duck drop edge pace move remove accept version promote merge transition place layout zoom cam text hook sfx music audio-fx"
    assert set(ops.split()) <= set(schema["data"]["operations"])
    assert "ve tools" in str(schema["data"]["tools"])
    assert set(schema["data"]["operations"]) <= schema["data"]["syntax"].keys()
    assert invoke("tools", "--search", "mute")["next"] == "ve show schema"
    assert invoke("tools", "--search", "speech match")["next"] == "ve run match-voice --help"
    plugins = invoke("tools")
    assert not plugins["findings"]
    assert set(BUILTIN) <= {row["name"] for row in plugins["data"]["tools"]}
    for name in BUILTIN:
        assert f"ve run {name}" in invoke("run", name, "--help")["data"]["help"]


def test_search_and_paging_preserve_trust_and_project(invoke, root):
    for i in range(101):
        plugin(root, f"extra{i:03}")
    # "extra" also matches the built-in analyzer's "Extract timecoded frames".
    assert [t["name"] for t in invoke("-C", root, "tools", "--search", "extra")["data"]["tools"]] == ["analyze"]
    assert invoke("-C", root, "tools", "--search", "extra100")["data"]["total"] == 0
    page = invoke("-C", root, "tools", "--search", "How BIG", TRUST)
    assert page["data"]["total"] == 101 and page["data"]["truncated"]
    assert len(page["data"]["tools"]) == 100
    last = invoke(*shlex.split(page["next"])[1:])
    assert not last["data"]["truncated"] and [t["name"] for t in last["data"]["tools"]] == ["extra100"]
    hit = invoke("-C", root, "tools", TRUST, "--search", "EXTRA100")["data"]
    assert hit == last["data"] | {"total": 1}
    assert "ve run extra100" in invoke(*shlex.split(last["next"])[1:])["data"]["help"]
    assert invoke("tools", "--offset", "-1", code=2)["fix"] == "ve tools --help"
    assert invoke("listen", "joins", "--track", "system", code=2)["fix"] == "ve listen at 0s-1s --track system"
