"""Screen selection and revision-safe analysis evidence."""

import hashlib
import shlex
import sys
from pathlib import Path

import pytest
from msgspec.structs import replace

from vedit.v2.arguments import parse
from vedit.v2.cli import dispatch
from vedit.v2.core.schema import CommitInfo, CutItem, ProjectDoc, Refused, SourceTrack
from vedit.v2.core.timeline import compile_timeline
from vedit.v2.ingest import read_indexes
from vedit.v2.store import load, save
from vedit.v2.tools.builtin import cursor_zoom
from vedit.v2.tools.registry import ToolCtx

CLICK = '[{"timeMs":3500,"cx":0.1,"cy":0.7,"interactionType":"click"}]'


@pytest.fixture
def screens(tmp_path: Path) -> ToolCtx:
    camera = SourceTrack("c0", "camera", "camera.mov", duration_s=8)
    left = SourceTrack("c1", "screen", "left.mov", duration_s=8)
    right = SourceTrack("c2", "screen", "right.mov", duration_s=8, offset_s=0.5)
    cuts = (CutItem("k1", "c0", "0s", "2s"), CutItem("k2", "c1", "0s", "4s"), CutItem("k3", "c2", "2s", "8s", speed=2))
    doc = ProjectDoc(sources={s.id: s for s in (camera, left, right)}, cuts=cuts)
    (tmp_path / "my clicks.json").write_text(CLICK)
    return ToolCtx(tmp_path, True, doc, compile_timeline(doc, {}))


def test_ambiguous_retry_selects_a_screen_after_camera(screens: ToolCtx, monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(Refused, match="c1, c2") as dry_exc:
        cursor_zoom.run(screens, {"file": "my clicks.json"})
    dry_retry = shlex.split(dry_exc.value.fix)
    assert "--dry" in dry_retry and "source=c1" in dry_retry

    live = ToolCtx(screens.root, False, screens.doc, screens.compiled)
    with pytest.raises(Refused, match="c1, c2") as exc:
        cursor_zoom.run(live, {"file": "my clicks.json"})
    retry = shlex.split(exc.value.fix)
    assert retry[:3] == ["ve", "run", "cursor-zoom"] and "--dry" not in retry
    assert "source=c1" in retry and "file=my clicks.json" in retry
    save(screens.root, replace(screens.doc, rev=1, state="ingested"), CommitInfo("init", "2026-01-01T00:00:00Z"))
    monkeypatch.chdir(screens.root)
    monkeypatch.setattr(sys, "argv", retry)
    dispatch(parse())
    assert len(load(screens.root).tracks.zooms) == 1

    # CLI retry preserves safety flags such as --dry, --scope and -C.
    monkeypatch.chdir(screens.root.parent)
    monkeypatch.setattr(
        sys, "argv", ["ve", "-C", str(screens.root), "run", "cursor-zoom", "file=my clicks.json", "--dry", "--scope", "visuals"]
    )
    with pytest.raises(Refused) as cli_exc:
        dispatch(parse())
    cli_retry = shlex.split(cli_exc.value.fix)
    assert (
        "-C" in cli_retry
        and str(screens.root) in cli_retry
        and "--dry" in cli_retry
        and "--scope" in cli_retry
        and "source=c1" in cli_retry
    )


@pytest.mark.parametrize("target", [None, "k3", "2s-9s"])
def test_source_and_target_preserve_source_clock(screens: ToolCtx, target: str | None) -> None:
    params = dict(file="my clicks.json", source="c2", min_dur="1")
    if target:
        params["target"] = target
    # Six seconds of lead-in, (3.5 + 0.5 - 2) / 2 seconds into k3, half a second before the click.
    assert [op.args[0] for op in cursor_zoom.run(screens, params).ops] == ["f195"]


@pytest.mark.parametrize("source", ["c0", "c99"])
def test_invalid_source_lists_only_screens(screens: ToolCtx, source: str) -> None:
    with pytest.raises(Refused, match="c1, c2"):
        cursor_zoom.run(screens, {"source": source, "min_dur": "30"})


def test_no_screen_sources(screens: ToolCtx) -> None:
    doc = replace(screens.doc, sources={"c0": screens.doc.sources["c0"]}, cuts=screens.doc.cuts[:1])
    with pytest.raises(Refused, match="(?i)no screen sources"):
        cursor_zoom.run(ToolCtx(screens.root, True, doc, compile_timeline(doc, {})), {"source": "c0"})


@pytest.mark.parametrize("target", ["k2", "0s-6s"])
def test_disjoint_source_and_target(screens: ToolCtx, target: str) -> None:
    with pytest.raises(Refused, match="c2.*does not appear.*target"):
        cursor_zoom.run(screens, {"source": "c2", "target": target})


def test_automatic_cursor_sidecars_also_support_source(screens: ToolCtx) -> None:
    for name in ("left", "right"):
        (screens.root / f"{name}.mov.cursor.json").write_text(CLICK)
    assert [op.args[0] for op in cursor_zoom.run(screens, {"min_dur": "1"}).ops] == ["f150", "f195"]
    assert [op.args[0] for op in cursor_zoom.run(screens, {"min_dur": "1", "source": "c2"}).ops] == ["f195"]


def analyze(project: Path, monkeypatch: pytest.MonkeyPatch, *args: str) -> ProjectDoc:
    monkeypatch.setattr(sys, "argv", ["ve", "run", "analyze", "from_json=events.json", "frames=false", *args])
    dispatch(parse())
    return load(project)


def stamp(path: Path) -> tuple[int, int]:
    stat = path.stat()
    return stat.st_ino, stat.st_mtime_ns


def test_analysis_history_survives_rejection_and_refresh(project: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    events = project / "events.json"
    events.write_text('[{"start":1,"end":2,"kind":"scene","text":"old"}]')
    original = analyze(project, monkeypatch)
    path = original.sources["c0"].index_path
    assert path
    manifest = Path(path)
    before = manifest.read_bytes()
    original_stamp = stamp(manifest)

    events.write_text('[{"start":1,"end":2,"kind":"scene","text":"new"}]')
    with pytest.raises(Refused, match="Out of scope: index"):
        analyze(project, monkeypatch, "--scope", "cuts")
    assert load(project) == original
    assert manifest.read_bytes() == before

    updated = analyze(project, monkeypatch)
    assert updated.rev == original.rev + 1
    assert updated.sources["c0"].index_path != path
    assert read_indexes(updated)["c0"].events[0].text == "new"
    assert read_indexes(load(project, original.rev))["c0"].events[0].text == "old"
    assert manifest.read_bytes() == before
    assert stamp(manifest) == original_stamp


def test_analysis_digest_reuse_and_dry_run(project: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (project / "events.json").write_text('[{"start":1,"end":2,"kind":"scene"}]')
    initial = load(project)
    assert analyze(project, monkeypatch, "--dry") == initial
    assert not list((project / ".ve/cache").glob("index-*.json"))

    first = analyze(project, monkeypatch)
    path = first.sources["c0"].index_path
    assert path
    manifest = Path(path)
    digest = hashlib.sha256(manifest.read_bytes()).hexdigest()
    assert manifest == project / ".ve/cache" / f"index-c0-{digest[:16]}.json"
    original_stamp = stamp(manifest)
    assert analyze(project, monkeypatch) == first
    assert stamp(manifest) == original_stamp
    assert list(manifest.parent.glob("index-*.json")) == [manifest]


def test_analysis_manifest_falls_back_when_hardlinks_fail(project: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (project / "events.json").write_text('[{"start":1,"end":2,"kind":"scene","text":"exfat"}]')

    def no_hardlink(self: Path, target: Path) -> None:
        raise PermissionError("hardlinks unsupported")

    monkeypatch.setattr(Path, "hardlink_to", no_hardlink)
    doc = analyze(project, monkeypatch)
    index_path = doc.sources["c0"].index_path
    assert index_path and Path(index_path).is_file()
    assert read_indexes(doc)["c0"].events[0].text == "exfat"


def test_analysis_manifest_cleans_temp_file_on_fsync_failure(project: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import os

    (project / "events.json").write_text('[{"start":1,"end":2,"kind":"scene","text":"diskfull"}]')
    monkeypatch.setattr(os, "fsync", lambda fd: (_ for _ in ()).throw(OSError("no space left")))
    with pytest.raises(OSError, match="no space left"):
        analyze(project, monkeypatch)
    assert not list((project / ".ve/cache").glob("tmp*"))
