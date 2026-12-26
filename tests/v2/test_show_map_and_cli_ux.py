"""`ve show map` on a cold cache, and errors that point at the command that was typed."""

import json
import sys
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from msgspec.structs import replace

from vedit import media
from vedit.v2 import signals, views
from vedit.v2.arguments import parse
from vedit.v2.cache import Cache
from vedit.v2.cli import main
from vedit.v2.core.schema import PRESETS, Canvas, CutItem, Refused, SourceTrack
from vedit.v2.core.timeline import CompiledTimeline, compile_timeline
from vedit.v2.signals import analyze_timeline, measure_timeline

Run = Callable[..., dict[str, Any]]
# Two sources of 90 seconds: one audio curve and three motion tiles each.
CURVES = 8


class Decodes:
    """Stands in for ffmpeg: records what ran at once, and holds each decode while `go` is clear."""

    def __init__(self) -> None:
        self.go = threading.Event()
        self.go.set()
        self.lock = threading.Lock()
        self.calls: list[tuple[str, int | None]] = []
        self.active: list[int | None] = []
        self.peak = self.peak_audio = 0

    def __call__(self, path: Path, tile: int | None, duration: float) -> list[float]:
        with self.lock:
            self.calls.append((path.name, tile))
            self.active.append(tile)
            self.peak = max(self.peak, len(self.active))
            self.peak_audio = max(self.peak_audio, self.active.count(None))
        try:
            assert self.go.wait(30)
            time.sleep(0.02)  # Long enough for the other workers to overlap.
            seed = ord(path.name[0]) + (tile or 0)
            count = int(duration * 4) if tile is None else signals.TILE_BUCKETS
            return [float((i * seed) % 17) for i in range(count)]
        finally:
            with self.lock:
                self.active.remove(tile)


@pytest.fixture
def decodes(monkeypatch: pytest.MonkeyPatch) -> Decodes:
    fake = Decodes()
    monkeypatch.setattr(signals, "_decode", fake)
    monkeypatch.setattr(signals, "_worker_limit", lambda: 4)
    return fake


def program(root: Path, sha256: str = "") -> CompiledTimeline:
    root.mkdir(exist_ok=True)
    sources: dict[str, SourceTrack] = {}
    for i, name in enumerate("ab"):
        (root / f"{name}.mp4").write_text(name)
        sources[f"c{i}"] = SourceTrack(
            f"c{i}", "screen", f"{name}.mp4", sha256=sha256 and sha256 + name, duration_s=90, width=160, height=90, audio=True
        )
    cuts = (CutItem("k1", "c0", "0s", "90s"), CutItem("k2", "c1", "0s", "90s"))
    return compile_timeline(replace(PRESETS["short"], canvas=Canvas(160, 90, 30), sources=sources, cuts=cuts), {})


@pytest.fixture
def cli(project: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> Run:
    def run(*args: str, code: int = 0) -> dict[str, Any]:
        monkeypatch.setattr(sys, "argv", ["ve", *args])
        assert main() == code
        out = json.loads(capsys.readouterr().out)
        return out if code else out["data"]

    return run


def cold(project: Path) -> None:
    for file in (project / ".ve/cache").glob("signals-*.json"):
        file.unlink()


def refusal(monkeypatch: pytest.MonkeyPatch, *args: str) -> tuple[str, str]:
    monkeypatch.setattr(sys, "argv", ["ve", *args])
    with pytest.raises(Refused) as error:
        parse()
    return str(error.value), error.value.fix


def test_parallel_decoding_matches_one_at_a_time(tmp_path: Path, decodes: Decodes) -> None:
    t = program(tmp_path / "parallel", "x")
    parallel = analyze_timeline(t, tmp_path / "parallel")
    assert 1 < decodes.peak <= 4 and decodes.peak_audio == 1
    assert len(decodes.calls) == len(set(decodes.calls)) == CURVES

    def serial(cache: Cache, root: Path, src: SourceTrack, kind: str, tile: int | None) -> list[float]:
        return decodes(root / src.media, tile, src.duration_s)

    root = tmp_path / "serial"
    assert parallel == analyze_timeline(program(root, "x"), root, curve=serial)
    decodes.calls.clear()
    assert measure_timeline(t, tmp_path / "parallel") == (parallel, CURVES, CURVES, (), 0) and not decodes.calls


def test_budget_stops_new_decodes_and_keeps_finished_ones(tmp_path: Path, decodes: Decodes) -> None:
    t = program(tmp_path, "x")
    decodes.go.clear()
    release = threading.Timer(0.6, decodes.go.set)
    release.start()
    measured = measure_timeline(t, tmp_path, budget_s=0.2)
    release.join()
    # Every worker was still on its first curve when the budget ran out.
    assert (measured.done, measured.total, measured.failed, measured.pending) == (4, CURVES, (), 4)
    assert len(decodes.calls) == 4 and not decodes.active
    assert measure_timeline(t, tmp_path, cache_only=True)[1:3] == (4, CURVES)
    assert measure_timeline(t, tmp_path)[1:3] == (CURVES, CURVES)
    assert len(decodes.calls) == len(set(decodes.calls)) == CURVES


def test_cache_only_never_reads_footage_without_a_digest(tmp_path: Path, decodes: Decodes, monkeypatch: pytest.MonkeyPatch) -> None:
    t = program(tmp_path)
    hashed: list[str] = []
    real = media.sha256

    def sha256(path: Path) -> str:
        hashed.append(path.name)
        return real(path)

    monkeypatch.setattr(media, "sha256", sha256)
    assert measure_timeline(t, tmp_path, cache_only=True)[1:3] == (0, CURVES)
    assert measure_timeline(t, tmp_path, budget_s=0)[1:3] == (0, CURVES)
    assert not hashed and not decodes.calls
    full = measure_timeline(t, tmp_path)
    assert full[1:3] == (CURVES, CURVES) and hashed == ["a.mp4", "b.mp4"]
    assert measure_timeline(t, tmp_path, cache_only=True) == full
    assert len(hashed) == 2 and len(decodes.calls) == CURVES


def test_an_interrupt_ends_the_running_decoders(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    started = threading.Event()

    def decode(*_: object) -> list[float]:
        started.set()
        media.run(["sleep", "30"])
        return []

    def join(self: threading.Thread, timeout: float | None = None) -> None:
        if started.wait(10) and not interrupted:
            interrupted.append(True)
            raise KeyboardInterrupt
        real(self, timeout)

    interrupted: list[bool] = []
    real = threading.Thread.join
    monkeypatch.setattr(signals, "_decode", decode)
    t = program(tmp_path, "x")
    monkeypatch.setattr(threading.Thread, "join", join)
    begin = time.monotonic()
    with pytest.raises(KeyboardInterrupt):
        measure_timeline(t, tmp_path)
    assert time.monotonic() - begin < 10
    assert not [thread for thread in threading.enumerate() if thread.name == "ve-curves"]
    assert not list((tmp_path / ".ve/cache").glob("signals-*.json"))


def test_map_reports_pending_signals_instead_of_empty_beats(cli: Run, project: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cold(project)
    decoded: list[object] = []
    with monkeypatch.context() as m:
        m.setattr(signals, "_decode", decoded.append)
        quick = cli("show", "map", "--quick")
        m.setattr(views, "MAP_BUDGET_S", 0)
        assert cli("show", "map") == quick and not decoded
    assert quick.pop("signals_pending") == dict(done=0, total=2)
    assert quick.pop("next") == "ve show map --wait"
    full = cli("show", "map", "--wait")
    assert full.keys() - quick.keys() == {"beats", "beats_total", "signals_bucket_s"}
    assert quick == {key: full[key] for key in quick}
    assert full["beats"]["visual_spikes"]
    assert cli("show", "map") == cli("show", "map", "--quick") == full
    cold(project)
    assert cli("show", "map") == full


def test_a_stopped_decoder_leaves_the_map_pending(cli: Run, project: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cold(project)

    def stopped(*_: object) -> list[float]:
        raise media.ToolStopped("stopped")

    monkeypatch.setattr(signals, "_decode", stopped)
    data = cli("show", "map")
    assert data["signals_pending"] == dict(done=0, total=2) and "beats" not in data and data["next"] == "ve show map --wait"
    waited = cli("show", "map", "--wait")
    assert waited["signals_pending"] == dict(done=0, total=2) and "beats" not in waited and "next" not in waited


def test_failed_decode_reports_failure_instead_of_false_silence(cli: Run, project: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cold(project)
    real = signals._decode

    def fail_audio(path: Path, tile: int | None, duration: float) -> list[float]:
        if tile is None:
            raise media.ToolFailed("corrupt audio")
        return real(path, tile, duration)

    monkeypatch.setattr(signals, "_decode", fail_audio)
    for flags in ((), ("--wait",), ("--quick",)):
        data = cli("show", "map", *flags)
        assert data["signals_failed"] == ["c0"]
        assert "beats" not in data and "signals_pending" not in data and "next" not in data

    # Empty decoded audio [] must also count as failed, never false silence.
    cold(project)
    monkeypatch.setattr(signals, "_decode", lambda path, tile, duration: [] if tile is None else real(path, tile, duration))
    empty = cli("show", "map", "--wait")
    assert empty["signals_failed"] == ["c0"] and "beats" not in empty and "signals_pending" not in empty


def test_short_tail_motion_tile_is_not_treated_as_failed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / "tail.mp4").write_text("tail")
    src = SourceTrack("c0", "screen", "tail.mp4", sha256="tailsha", duration_s=30.1, width=160, height=90, audio=True)
    t = compile_timeline(
        replace(PRESETS["short"], canvas=Canvas(160, 90, 30), sources={"c0": src}, cuts=(CutItem("k1", "c0", "0s", "30.1s"),)),
        {},
    )
    monkeypatch.setattr(
        signals,
        "_decode",
        lambda path, tile, duration: [0.5] * 120 if tile is None else ([1.0] * 120 if tile == 0 else []),
    )
    measured = measure_timeline(t, tmp_path)
    assert (measured.done, measured.total, measured.failed, measured.pending) == (3, 3, (), 0)
    assert measured.signals["motion"] and measured.signals["audio"]


def test_map_flags_only_fit_map(monkeypatch: pytest.MonkeyPatch) -> None:
    assert refusal(monkeypatch, "show", "cuts", "--quick") == ("--quick requires map", "ve show map --quick")
    assert refusal(monkeypatch, "show", "--wait") == ("--wait requires map", "ve show map --wait")
    message, fix = refusal(monkeypatch, "show", "map", "--quick", "--wait")
    assert "not allowed with" in message and fix == "ve show --help"


def test_bare_cache_shows_status(cli: Run) -> None:
    assert cli("cache") == cli("cache", "status")
    assert cli("cache", "nope", code=2)["fix"] == "ve cache --help"


@pytest.mark.parametrize(
    ("args", "fix"),
    [
        (("comment", "add", "--at", "2s", "msg"), "ve comment add --help"),
        (("comment", "add", "2s"), "ve comment add --help"),
        (("comment", "resolve", "n1", "--xy", "0,0"), "ve comment resolve --help"),
        (("comment", "nope"), "ve comment --help"),
        (("show", "nope"), "ve show --help"),
        (("show", "map", "--nope"), "ve show --help"),
        (("show", "index", "--limit", "0"), "ve show --help"),
        (("render", "--codec", "nope"), "ve render --help"),
        (("--nope", "show"), "ve --help"),
        (("nope",), "ve --help"),
        ((), "ve --help"),
    ],
)
def test_errors_point_at_the_failing_command(monkeypatch: pytest.MonkeyPatch, args: tuple[str, ...], fix: str) -> None:
    assert refusal(monkeypatch, *args)[1] == fix


@pytest.mark.parametrize(
    ("mode", "fix"),
    [
        ("sections", "ve review section intro"),
        ("digest", "ve review section intro"),
        ("words", "ve show words --search intro"),
        ("index", "ve show index --search intro"),
        ("cuts", "ve show cuts --span intro"),
        ("tracks", "ve show tracks --span intro"),
        ("status", "ve show status"),
        ("beats", "ve show beats"),
        ("map", "ve show map"),
        ("findings", "ve show findings"),
        ("schema", "ve show schema"),
    ],
)
def test_show_refuses_a_target_it_would_ignore(monkeypatch: pytest.MonkeyPatch, mode: str, fix: str) -> None:
    assert refusal(monkeypatch, "show", mode, "intro") == (f"ve show {mode} takes no target, got intro", fix)


@pytest.mark.parametrize(("mode", "target"), [("at", "1s"), ("comments", "all"), ("joins", "j1"), ("unused", "c0")])
def test_show_keeps_the_targets_it_uses(monkeypatch: pytest.MonkeyPatch, mode: str, target: str) -> None:
    monkeypatch.setattr(sys, "argv", ["ve", "show", mode, target])
    assert parse().target == target
