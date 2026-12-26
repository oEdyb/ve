import json
import subprocess
import sys

import msgspec
import pytest

from vedit.v2 import cli, play
from vedit.v2.core import swarm
from vedit.v2.core.ops import apply_batch, apply_ops, parse_op
from vedit.v2.core.schema import AssetItem, CommitInfo, Conflict, CutItem, Op, ProjectDoc, SourceTrack
from vedit.v2.core.swarm import collide
from vedit.v2.store import load, save
from vedit.v2.tools.registry import Result, ToolSpec


@pytest.fixture
def ve(tmp_path, monkeypatch, capsys):
    doc = ProjectDoc(state="ingested", sources={"c0": SourceTrack("c0", "screen", "test.mp4", duration_s=10)})
    save(
        tmp_path,
        apply_ops(doc, [parse_op("keep c0@0s-c0@3s"), parse_op("keep c0@3s-c0@6s")])[0],
        CommitInfo("init", "2026-01-01T00:00:00Z"),
    )

    def invoke(*args, error=None):
        before = load(tmp_path)
        monkeypatch.setattr(sys, "argv", ["ve", "-C", str(tmp_path), *map(str, args)])
        status = cli.main()
        payload = json.loads(capsys.readouterr().out)
        assert status == (2 if error else 0), payload
        if error:
            assert payload["code"] == error
            assert load(tmp_path) == before
            assert not (tmp_path / f".ve/history/r{before.rev + 1}.json").exists()
            return payload["error"]
        return payload["data"]

    return invoke


def test_provenance(ve, tmp_path, monkeypatch):
    assert msgspec.json.decode(b'{"name":"hook","args":["0s","hi"]}', type=Op).by == ""
    assert msgspec.json.decode(b'{"id":"k1","source":"c0","start":"0s","end":"1s"}', type=CutItem).by == ""
    ve("do", "keep c0@6s-c0@8s", "text k1 hi", "zoom k2 2", "--by", "a.1")
    ve("do", "pace k3 speed=2", "music k2 beat", "--by", "b")
    ve("do", "move k3 0", "text k3 plain")
    assert load(tmp_path).cuts[0].by == "b"
    data = ve("show", "tracks")
    assert {p["id"]: p.get("by") for p in data["pins"]} == {"t1": "a.1", "z1": "a.1", "music1": "b", "t2": None}
    monkeypatch.setattr(play, "analyze_timeline", lambda *_: {"bucket_s": 1, "motion": [], "audio": []})
    texts = play.stage_state(tmp_path)["tracks"]["texts"]
    assert texts[0]["by"] == "a.1" and "by" not in texts[1]
    ve("undo", "--by", "a.1")
    doc = load(tmp_path)
    assert doc == load(tmp_path, 5) and doc.cuts == load(tmp_path, 4).cuts
    assert {o["id"] for o in ve("show", "tracks")["tracks"]} == {"music1", "t2"}
    assert ve("undo", "--by", "a.1", error="REFUSED") == "No track ops by a.1"
    ve("undo", "--by", "b", "--to", 2, error="REFUSED")
    for name in ("", "bad name", "a/b"):
        ve("do", "drop k1", "--by", name, error="REFUSED")


def test_bulk_remove(ve, tmp_path):
    ve("do", "text k1 first", "text k1 second", "zoom k2 2", "text k2 third")
    before = load(tmp_path)
    for target in ("t1", "t99"):
        assert ve("do", "remove t1", f"remove {target}", error="REFUSED") == "Unknown track item"

    ops = (parse_op("remove z1"), parse_op("remove t2"))
    updated, changes, recorded = apply_batch(before, ops)
    assert recorded == ops and changes == ["remove", "remove"]
    assert updated.rev == before.rev + 1 and updated.counters == before.counters
    assert updated.tracks.zooms == ()
    assert updated.tracks.texts == (before.tracks.texts[0], before.tracks.texts[2])


def test_scope(ve):
    ve("do", "text k1 hello", "--scope", "visuals,0s-3s")
    ve("do", "sfx f90 sound", "--scope", "audio", "--scope", "k2")
    for op, scope in [
        ("remove t1", "audio"),
        ("remove t1", "k2"),
        ("hook 2s hello", "visuals,f0-f90"),
        ("text 0s hi", "audio,k1"),
        ("drop k2", "cuts,k1"),
        ("move k1 1", "k1"),
        ("edge k1 end c0@4s", "k1"),
        ("version a", "cuts"),
        ("accept X y", "visuals"),
        ("text f999 hi", "k2"),
        ("zoom k1 2", "unknown"),
    ]:
        assert ve("do", op, "--scope", scope, error="REFUSED").startswith("Out of scope:")
    ve("do", "remove t1", "--scope", "visuals,k1")
    ve("do", "pace k1 speed=2", "--scope", "cuts,k1", error="REFUSED")
    ve("do", "pace k1 lead=0.2", "--scope", "cuts,k1")
    ve("do", "pace k1 speed=2", "--scope", "cuts")


def test_run(ve, monkeypatch, tmp_path):
    result = Result({}, (parse_op("zoom k2 2"),), {"pic": AssetItem("pic.png", "image", "abc", span="90-180")})
    monkeypatch.setattr(cli, "discover", lambda *_: {"tool": ToolSpec("tool", "", {}, lambda *_: result)})
    ve("run", "tool", "--scope", "k1", error="REFUSED")
    ve("run", "tool", "--scope", "audio", error="REFUSED")
    ve("do", "text k1 hello")
    data = ve("run", "tool", "--scope", "visuals,k2", "--by", "bot", "--merge", "--rev", 1)
    assert data["merged_from"] == 1 and load(tmp_path).tracks.zooms[0].by == "bot"
    assert "pic" in ve("run", "tool", "--merge", "--rev", 2, error="CONFLICT")
    asset_only = Result({}, (), {"matte": AssetItem("m.mkv", "alpha", "def", span="0-90")})
    monkeypatch.setattr(cli, "discover", lambda *_: {"matte": ToolSpec("matte", "", {}, lambda *_: asset_only)})
    ve("run", "matte", "--scope", "audio", error="REFUSED")
    ve("run", "matte", "--scope", "k2", error="REFUSED")
    ve("run", "matte", "--scope", "visuals,k1")


def test_interleaved_captions_skip_disjoint_pairs():
    comparisons = 0

    class Frame(int):
        def __lt__(self, other):
            nonlocal comparisons
            comparisons += 1
            return super().__lt__(other)

    def pins(offset):
        for i in range(offset, 512, 2):
            yield Op("text", (), f"t{i}"), Frame(i), Frame(i + 1)

    # Alternating one-frame captions touch but never share a frame.
    collide(pins(0), pins(1))
    assert comparisons < 256 * 32


def test_collision_reports_first_pair_in_edit_order():
    left = [(Op("text", (), "gap"), 4, 6), (Op("hook", (), "hit"), 8, 10), (Op("text", (), "later"), 1, 3)]
    right = [
        (Op("zoom", (), "other"), 0, 10),
        (Op("text", (), "first"), 9, 12),
        (Op("text", (), "wide"), 6, 14),
        (Op("text", (), "nested"), 7, 8),
        (Op("text", (), "early"), 0, 4),
    ]
    with pytest.raises(Conflict) as exc:
        collide(left, right)
    assert str(exc.value) == "texts: hit [8,10) overlaps first [9,12)"


def test_audio_merge_checks_each_effect_a_bounded_number_of_times(monkeypatch):
    calls = 0
    slot = swarm.effect_slot

    def counted(op):
        nonlocal calls
        calls += 1
        return slot(op)

    monkeypatch.setattr(swarm, "effect_slot", counted)

    def pins(offset, track):
        for i in range(offset, 512, 2):
            yield Op("audio-fx", (f"k{i}", "gain=1", f"track={track}"), f"afx{i}"), i, i + 1

    collide(pins(0, "microphone"), [*pins(0, "system"), *pins(1, "all")])
    assert calls < 768 * 4


def test_audio_merge_preserves_first_overlap_before_later_target_conflict():
    incoming = Op("audio-fx", ("k1", "gain=1", "track=microphone"), "new")
    matched = Op("audio-fx", ("k1", "gain=1", "layer=match"), "matched")
    earlier = Op("audio-fx", ("k2", "gain=1"), "earlier")
    later = Op("audio-fx", ("k1", "gain=2", "track=microphone"), "later")
    with pytest.raises(Conflict) as exc:
        collide([(incoming, 0, 3)], [(matched, 0, 3), (earlier, 2, 4), (later, 5, 6)])
    assert str(exc.value) == "audio_fx: new [0,3) overlaps earlier [2,4)"


def test_audio_merge_only_fails_on_malformed_effect_when_reached():
    incoming = (Op("audio-fx", ("k1", "gain=1"), "new"), 0, 3)
    overlap = (Op("audio-fx", ("k2", "gain=2"), "first"), 2, 4)
    target = (Op("audio-fx", ("k1", "gain=3"), "same"), 5, 6)
    malformed = (Op("audio-fx", (), "broken"), 7, 8)
    with pytest.raises(Conflict) as exc:
        collide([incoming], [overlap, malformed])
    assert str(exc.value) == "audio_fx: new [0,3) overlaps first [2,4)"
    with pytest.raises(Conflict) as exc:
        collide([incoming], [target, malformed])
    assert str(exc.value) == "audio-fx target k1 (new, same)"
    with pytest.raises(IndexError, match="tuple index out of range"):
        collide([incoming], [malformed, overlap])
    with pytest.raises(IndexError, match="tuple index out of range"):
        collide([incoming], [malformed])


def test_audio_target_conflict_even_without_overlap():
    incoming = Op("audio-fx", ("k1", "gain=1", "track=system"), "new")
    mic = Op("audio-fx", ("k1", "gain=2", "track=microphone"), "mic")
    both = Op("audio-fx", ("k1", "gain=3"), "both")
    with pytest.raises(Conflict) as exc:
        collide([(incoming, 0, 3)], [(mic, 0, 3), (both, 5, 6)])
    assert str(exc.value) == "audio-fx target k1 (new, both)"


def test_merge(ve):
    ve("do", "text k1 hello", "audio-fx k2 gain=1")
    flags = ("--merge", "--rev", 1)
    assert "texts" in ve("do", "hook f89 hey", *flags, error="CONFLICT")
    assert "k2" in ve("do", "audio-fx k2 gain=2", *flags, error="CONFLICT")
    ve("do", "remove t1", *flags, error="CONFLICT")
    ve("do", "drop k2", *flags, error="CONFLICT")
    ve("do", "zoom k2 2", *flags, "--scope", "k1", error="REFUSED")
    assert ve("do", "text k2 world", "zoom k1 2", *flags, "--by", "bot")["merged_from"] == 1
    ve("do", "remove t1")
    ve("do", "remove t1", "--merge", "--rev", 3, error="CONFLICT")
    ve("do", "drop k1")
    ve("do", "text k2 hi", *flags, error="CONFLICT")
    ve("do", "text k2 hi", "--merge", error="REFUSED")
    for rev in (-1, 0, 999):
        ve("do", "text k2 hi", "--merge", "--rev", rev, error="CONFLICT")


def test_parallel(ve, tmp_path):
    writers = [
        subprocess.Popen(
            [sys.executable, "-m", "vedit.v2.cli", "-C", str(tmp_path), "do", f"text k{i} hi", "--rev", "1", "--merge", "--by", str(i)],
            stdout=subprocess.PIPE,
        )
        for i in (1, 2)
    ]
    results = [json.loads(p.communicate(timeout=20)[0]) for p in writers]
    assert all(p.returncode == 0 for p in writers), results
    assert sorted(r["rev"] for r in results) == [2, 3]
    assert {o.by for o in load(tmp_path).tracks.texts} == {"1", "2"}


def test_promote(ve, tmp_path):
    ve("do", "version alt", "text 0s main")
    ve("do", "keep c0@6s-c0@8s", "text alt:k1 hello", "zoom alt:k1 2", "remove alt:z1", "--alt", "alt", "--by", "writer")
    ve("do", "promote alt", "--alt", "alt", error="REFUSED")
    ve("do", "promote alt", "--by", "editor")
    doc = load(tmp_path)
    assert not doc.versions and not doc.tracks.zooms and doc.rev == 4
    assert doc.cuts[-1].by == "writer"
    assert doc.tracks.texts[-1] == Op("text", ("k3", "hello"), "t2", "writer")


@pytest.mark.parametrize("second", ["text k2 world", "hook k1 collision", "drop k2"])
def test_branches(ve, tmp_path, second):
    ve("do", "version one", "version two")
    ve("do", "text k1 hello", "--alt", "one", "--by", "a")
    ve("do", second, "--alt", "two", "--by", "b")
    ve("do", "merge one one", error="REFUSED")
    if second.startswith("text"):
        ve("do", "merge one two")
        doc = load(tmp_path)
        assert doc.rev == 5 and not doc.versions and [o.by for o in doc.tracks.texts] == ["a", "b"]
    else:
        ve("do", "merge one two", error="CONFLICT")
        ve("do", "text k1 main")
        ve("do", "merge one", error="CONFLICT")


def test_alt_rebase(ve, tmp_path):
    ve("do", "version side")
    ve("do", "text k1 first", "--alt", "side")
    flags = ("--alt", "side", "--merge", "--rev", 2)
    ve("do", "text k1 conflict", *flags, error="CONFLICT")
    ve("do", "text k2 second", *flags, "--scope", "visuals,k2", "--by", "bot")
    ve("do", "text k2 second", "--alt", "side")
    assert not load(tmp_path).tracks.texts and load(tmp_path) == load(tmp_path, 4)
    ve("do", "promote side")
    ve("do", "zoom k1 2", *flags, error="CONFLICT")


@pytest.mark.parametrize("manual_on", ["main", "sibling"])
def test_merge_preserves_manual_and_matched_gains(ve, tmp_path, manual_on):
    ve("do", "version polish")
    manual = "audio-fx k2 gain=-2 track=microphone dur=0.5s"
    matched = "audio-fx k2 gain=4 track=microphone layer=match"
    if manual_on == "main":
        ve("do", manual)
    else:
        ve("do", "version sibling")
        ve("do", manual, "--alt", "sibling")
    ve("do", matched, "--alt", "polish")
    ve("do", "merge polish" if manual_on == "main" else "merge sibling polish")
    assert [op.args for op in load(tmp_path).tracks.audio_fx] == [
        ("k2", "gain=-2", "track=microphone", "dur=0.5s"),
        ("k2", "gain=4", "track=microphone", "layer=match"),
    ]


@pytest.mark.parametrize("op", ["remove t1", "audio-fx k2 gain=1", "audio-fx k2 gain=1 track=microphone layer=match"])
def test_branch_targets(ve, op):
    ve("do", "version left", "version right", "text k1 hi")
    for alt in ("left", "right"):
        ve("do", op, "--alt", alt)
    ve("do", "merge left right", error="CONFLICT")


def test_promotion_keeps_identical_main_items(ve, tmp_path):
    ve("do", "version side", "text k1 hi", "--by", "original")
    ve("do", "text k1 hi", "remove side:t1", "keep c0@0s-c0@3s", "pace side:k1 speed=2", "--alt", "side")
    ve("do", "promote side")
    doc = load(tmp_path)
    assert doc.tracks.texts == (Op("text", ("k1", "hi"), "t1", "original"),)
    assert [(c.id, c.speed) for c in doc.cuts] == [("k1", 1), ("k2", 1), ("k3", 2)]


def test_undo_monotonic_and_competing_parallel(ve, tmp_path):
    ve("do", "text k1 first")
    ve("undo")
    assert load(tmp_path).rev == 3 and not load(tmp_path).tracks.texts
    ve("do", "text k2 second")
    assert load(tmp_path).rev == 4
    # A stale agent holding rev 2 (from before undo) sees the real r2 history and is refused.
    ve("do", "text k2 clash", "--rev", 2, error="REFUSED")
    ve("do", "text k2 clash", "--rev", 2, "--merge", error="CONFLICT")
    # Competing parallel writers on overlapping span: one wins, one gets CONFLICT.
    rev = str(load(tmp_path).rev)
    writers = [
        subprocess.Popen(
            [sys.executable, "-m", "vedit.v2.cli", "-C", str(tmp_path), "do", f"text k1 w{i}", "--rev", rev, "--merge"],
            stdout=subprocess.PIPE,
        )
        for i in (1, 2)
    ]
    results = [json.loads(p.communicate(timeout=20)[0]) for p in writers]
    assert sorted(p.returncode for p in writers) == [0, 2]
    assert [r["code"] for r in results if not r["ok"]] == ["CONFLICT"]


def test_merge_replace_and_dry_runs(ve, tmp_path):
    ve("do", "text k1 old", "audio-fx k2 gain=1", "version fix")
    ve("do", "remove t1", "text k1 new", "audio-fx k2 gain=3", "--alt", "fix")
    dry = ve("do", "merge fix", "--dry")
    assert dry["dry"] and dry["would_rev"] == load(tmp_path).rev + 1 and "fix" in load(tmp_path).versions
    ve("do", "merge fix")
    doc = load(tmp_path)
    assert [t.args for t in doc.tracks.texts] == [("k1", "new")]
    assert [a.args for a in doc.tracks.audio_fx] == [("k2", "gain=3")]
    # Idempotent dry run does not report a phantom rev bump.
    noop = ve("do", "text k1 new", "--dry")
    assert noop["would_rev"] == doc.rev


def test_promote_keep_run(ve, tmp_path):
    ve("do", "version alt")
    lines = ["keep c0@0s-c0@3s speed=2", "keep c0@0s-c0@3s", *(f"keep c0@{i}s-c0@{i + 1}s" for i in range(3, 10))]
    data = ve("do", *lines, "keep c0@1s-c0@2s before=alt:k8", "text alt:k8 last", "--alt", "alt", "--by", "writer")
    assert data["changes"] == ["keep"] * 9 + ["text"]
    assert len(load(tmp_path).versions["alt"].ops) == 11
    ve("do", "promote alt")
    doc = load(tmp_path)
    assert [c.id for c in doc.cuts] == [*(f"k{i}" for i in range(1, 10)), "k11", "k10"]
    assert doc.cuts[2] == CutItem("k3", "c0", "c0@0s", "c0@3s", speed=2, by="writer")
    assert doc.tracks.texts == (Op("text", ("k10", "last"), "t1", "writer"),)
    assert doc.next_id == doc.counters["k"] == 12


def test_promote_caption_batch(ve, tmp_path):
    ve("do", "version side", "text k1 hi", "--by", "original")
    ve("do", "text k1 hi", "text k1 hi", "hook k2 bye", "--alt", "side", "--by", "writer")
    assert ve("do", "promote side")["created"] == ["t2", "t3"]
    doc = load(tmp_path)
    assert doc.tracks.texts == (
        Op("text", ("k1", "hi"), "t1", "original"),
        Op("text", ("k1", "hi"), "t2", "writer"),
        Op("hook", ("k2", "bye"), "t3", "writer"),
    )
    assert doc.counters["t"] == 4 and "side:t" not in doc.counters


def test_promote_caption_batch_after_cut_removed(ve):
    ve("do", "version side")
    ve("do", "text k1 hi", "text k2 bye", "--alt", "side")
    ve("do", "drop k2")
    assert ve("do", "promote side", error="REFUSED") == "Unknown cut"


def test_stale_bulk_removal_scans_pins_a_bounded_number_of_times(ve, tmp_path, monkeypatch):
    from vedit.v2.core import swarm

    ve("do", *(f"text k1 item{i}" for i in range(64)))
    ve("do", "zoom k2 2")
    scans = 0

    class Pins(tuple):
        def __iter__(self):
            nonlocal scans
            scans += 1
            return super().__iter__()

    compile_original = swarm.compile_timeline

    def counted(*args, **kwargs):
        timeline = compile_original(*args, **kwargs)
        return msgspec.structs.replace(timeline, pins=Pins(timeline.pins))

    monkeypatch.setattr(swarm, "compile_timeline", counted)
    ve("do", *(f"remove t{i}" for i in range(64, 0, -1)), "--merge", "--rev", 2)
    tracks = load(tmp_path).tracks
    assert not tracks.texts and len(tracks.zooms) == 1
    assert scans < 10
