import json
import os
import signal
import sys
import threading
from types import SimpleNamespace
from urllib.error import HTTPError
from urllib.request import urlopen

import pytest
from msgspec.structs import replace

from vedit.v2 import cli, ingest, play, store
from vedit.v2.core.diff import diff_docs, diff_timelines
from vedit.v2.core.schema import AssetItem, CommitInfo, Refused, SourceTrack
from vedit.v2.core.timeline import compile_timeline
from vedit.v2.tools.registry import Result, ToolSpec


@pytest.fixture
def ve(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    # init validates the input file before the mocked probe supplies offline metadata.
    (tmp_path / "a").touch()
    monkeypatch.setattr(ingest, "track", lambda *a, **kw: SourceTrack("c0", "screen", "offline.mp4", duration_s=6))

    def invoke(*args, error=False):
        monkeypatch.setattr(sys, "argv", ["ve", *args])
        status = cli.main()
        payload = json.loads(capsys.readouterr().out)
        assert status == (2 if error else 0), payload
        if error:
            assert payload["fix"]
            return payload["error"]
        if args[0] == "log":
            assert payload["findings"] == [] and payload["findings_total"] == 0 and payload["rev"] == payload["data"]["head_rev"]
        return payload["data"]

    return invoke


def test_single_init_and_immutable_history(ve, tmp_path, monkeypatch):
    writes = []
    atomic = store.atomic

    def record(path, data):
        writes.append((path.name, data))
        atomic(path, data)

    monkeypatch.setattr(store, "atomic", record)
    (tmp_path / "script").write_text("one\ntwo\n")
    ve("init", "a", "--script", "script")
    doc = store.load(tmp_path, 1)
    assert doc.over["script"] == ["one", "two"] and doc.commit.kind == "init"
    store.save(tmp_path, writes[0][1], doc.commit)
    assert [name for name, _ in writes].count("r1.json") == 1
    with pytest.raises(Refused, match="History r1 already exists"):
        store.save(tmp_path, doc, replace(doc.commit, msg="different"))
    assert store.load(tmp_path) == store.load(tmp_path, 1) == doc
    assert ve("do", "version main", error=True) == "Reserved version name: main"
    for bad in ["a\nb", "x" * 241, "a\t", "\x7f"]:
        ve("do", "version a", "-m", bad, error=True)
    for args in [("--limit", "201"), ("--limit", "0"), ("--by", "a b")]:
        ve("log", *args, error=True)
    assert not (tmp_path / ".ve/history/r2.json").exists()


def test_commits(ve, tmp_path, monkeypatch):
    ve("init", "a")
    ve("do", "text k1 hi", "--by", "bob", "-m", "  hi  ")
    ve("do", "zoom k1 2", "--dry")
    ve("do", "text k1 hi", "--msg", "duplicate")
    assert not (tmp_path / ".ve/history/r3.json").exists()
    ve("do", "zoom k1 2", "--merge", "--rev", "1", "--msg", "zoom")
    ve("undo", "--by", "bob")
    ve("undo", "--to", "2", "-m", "restore")
    ve("undo")
    entries = ve("log")["entries"]
    assert [e["kind"] for e in entries] == ["undo", "undo", "undo_by", "do", "do", "init"]
    assert entries[0]["restores"] == 1 and entries[0]["msg"] == "undo to r1"
    assert entries[1]["parent_rev"] == 4 and entries[1]["restores"] == 2 and entries[1]["msg"] == "restore"
    assert entries[2]["removed_by"] == "bob" and entries[2]["msg"] == "undo ops by bob"
    assert entries[3]["merged_from"] == 1 and entries[3]["msg"] == "zoom"
    assert entries[4]["msg"] == "hi" and entries[4]["ops"] == ["text"]
    asset = Result({}, (), {"pic": AssetItem("p", "image", "abc")})
    monkeypatch.setattr(cli, "discover", lambda *_: {"pic": ToolSpec("pic", "", {}, lambda *_: asset)})
    ve("run", "pic", "--msg", "asset", "--by", "bot")
    ve("run", "pic", "-m", "duplicate")
    entry = ve("log", "--by", "bot")["entries"][0]
    assert entry["kind"] == "run" and entry["tool"] == "pic" and entry["msg"] == "asset"
    assert entry["ops"] == ["assets"] and entry["changes"] == {"assets": "+1"} and store.load(tmp_path).rev == 7


def test_history(ve, tmp_path, monkeypatch):
    ve("init", "a")
    folder = tmp_path / ".ve/history"
    legacy = json.loads((folder / "r1.json").read_text())
    legacy.pop("commit")
    (folder / "r1.json").write_text(json.dumps(legacy))
    doc = store.load(tmp_path, 1)
    for rev in (2, 4, 10):
        store.save(tmp_path, replace(doc, rev=rev), CommitInfo("do", store.now_utc()))
    for name in ("r11", "r02", "r0", "r3x"):
        (folder / f"{name}.json").write_text("invalid")
    monkeypatch.setattr(cli, "read_words", lambda *_: pytest.fail("offline"))
    page = ve("log", "--limit", "2")
    assert page["total"] == 4 and page["truncated"] and page["next_before"] == 4
    assert [(e["rev"], e["parent_rev"]) for e in page["entries"]] == [(10, 4), (4, 2)]
    last = ve("log", "--before", "4")
    assert [e["rev"] for e in last["entries"]] == [2, 1] and last["next_before"] is None
    assert last["entries"][1]["kind"] == "legacy"
    (folder / "r4.json").write_text("{")
    entries = ve("log")["entries"]
    assert entries[1]["error"] and entries[1]["fix"] and entries[2]["changes"] == {}


def test_alt_diff_and_api(ve, tmp_path):
    ve("init", "a")
    ve("do", "version alt")
    a = store.load(tmp_path)
    ve("do", "text 0s hello dur=1s", "--alt", "alt", "--by", "bot")
    b = store.load(tmp_path)
    assert diff_docs(a, b) == {"versions": "~1"}
    assert diff_docs(a, b, "alt") == {"texts": "+1"}
    assert diff_docs(None, a)["cuts"] == "+1"
    assert diff_timelines(compile_timeline(a, {}, "alt"), compile_timeline(b, {}, "alt")) == dict(
        duration_delta_s=0, counts={"texts": "+1"}, changed_spans=[dict(start_s=0, end_s=1, kind="text", side="b")]
    )
    ve("do", "pace k1 speed=2")
    delta = diff_timelines(compile_timeline(b, {}), compile_timeline(store.load(tmp_path), {}))
    assert delta["duration_delta_s"] == -3 and delta["counts"] == {"cuts": "~1"}
    page = ve("log", "--alt", "alt", "--by", "bot")
    assert page["total"] == 1 and page["entries"][0]["changes"] == {"texts": "+1"}
    with play.create_server(tmp_path) as server:
        thread = threading.Thread(target=server.serve_forever)
        thread.start()
        try:
            url = f"http://127.0.0.1:{server.server_port}/api/log"
            with urlopen(url + "?limit=1&before=4&by=bot&alt=alt", timeout=3) as response:
                assert json.load(response) == page
            with pytest.raises(HTTPError) as err:
                urlopen(url + "?limit=bad", timeout=3)
            assert json.load(err.value)["fix"] == "ve log --help"
        finally:
            server.shutdown()
            thread.join()


@pytest.mark.parametrize("kind", ["merge", "promote"])
def test_branch_commit(ve, kind):
    ve("init", "a")
    ve("do", "version cut")
    ve("do", "text k1 hi", "--alt", "cut")
    ve("do", f"{kind} cut", "-m", "ship")
    entry = ve("log", "--alt", "main")["entries"][0]
    assert entry["kind"] == kind and entry["msg"] == "ship" and entry["changes"]["texts"] == "+1"


def test_failed_undo_and_read_only_tool(ve, tmp_path, monkeypatch):
    ve("init", "a")
    ve("do", "text k1 hi")
    monkeypatch.setattr(cli, "discover", lambda *_: {"info": ToolSpec("info", "", {}, lambda *_: "ok")})
    ve("run", "info", "-m", "inspect")

    def refuse(*_):
        raise Refused("offline", "ve show status")

    monkeypatch.setattr(cli, "read_words", refuse)
    assert ve("undo", error=True) == "offline"
    assert store.load(tmp_path).rev == 2 and not (tmp_path / ".ve/history/r3.json").exists()
    assert store.undo(tmp_path, by="alice").commit.by == "alice"


def test_interrupted_publication(ve, tmp_path, monkeypatch):
    ve("init", "a")
    atomic = store.atomic

    def crash(path, data):
        if path.name == "ve.json":
            raise KeyboardInterrupt
        atomic(path, data)

    with monkeypatch.context() as patch:
        patch.setattr(store, "atomic", crash)
        with pytest.raises(KeyboardInterrupt):
            ve("do", "version orphan")
    assert store.load(tmp_path).rev == 1 and "orphan" in store.load(tmp_path, 2).versions
    ve("do", "version retry")
    assert store.load(tmp_path) == store.load(tmp_path, 2)
    assert list(store.load(tmp_path).versions) == ["retry"]


def test_strict_options(ve):
    assert ve("show", "cuts", "--rev", "1", error=True) == "--rev is only supported with ve show comments"
    assert "--span" in ve("show", "comments", "--span", "1s", error=True)
    assert ve("do", "--msg", "x" * 241, error=True) == "Message exceeds 240 characters"
    assert ve("log", "--by", "a b", error=True) == "Invalid agent"


def test_ripple_diff():
    from vedit.v2.core.schema import Op, ProjectDoc
    from vedit.v2.core.timeline import CompiledTimeline, Shot

    shots = tuple(Shot(f"k{i}", "c0", i * 30, i * 30 + 30, i, i + 1, 1, i, i + 1) for i in range(8))
    pin = Op("text", ("k7", "end"), "t1")
    a = CompiledTimeline(ProjectDoc(), shots, (), ((pin, 210, 240),))
    tail = tuple(
        replace(
            s,
            start_frame=s.start_frame - 6,
            end_frame=s.end_frame - 6,
            audio_start_s=s.audio_start_s - 0.2,
            audio_end_s=s.audio_end_s - 0.2,
        )
        for s in shots[1:]
    )
    b = replace(a, shots=(replace(shots[0], end_frame=24, end_s=0.8, audio_end_s=0.8), *tail), pins=((pin, 204, 234),))
    assert diff_timelines(a, b)["changed_spans"] == [dict(start_s=0, end_s=0.8, kind="cut", side="both")]
    assert diff_timelines(a, replace(a, pins=()))["changed_spans"] == [dict(start_s=7, end_s=8, kind="text", side="a")]
    swapped = (replace(shots[1], start_frame=0, end_frame=30), replace(shots[0], start_frame=30, end_frame=60), *shots[2:])
    assert diff_timelines(a, replace(a, shots=swapped))["changed_spans"] == [
        dict(start_s=0, end_s=1, kind="cut", side="both"),
        dict(start_s=1, end_s=2, kind="cut", side="both"),
    ]


def test_stage_log_reuses_only_unchanged_pairs(ve, tmp_path, monkeypatch):
    ve("init", "a")
    ve("do", "text k1 hi")
    ve("do", "zoom k1 2")
    folder = tmp_path / ".ve/history"
    compared = []
    original = store.diff_docs

    def record(a, b, alt):
        compared.append(b.rev)
        return original(a, b, alt)

    monkeypatch.setattr(store, "diff_docs", record)
    with play.create_server(tmp_path) as server:
        thread = threading.Thread(target=server.serve_forever)
        thread.start()

        def page():
            with urlopen(server.url + "api/log", timeout=3) as response:
                return json.load(response)["entries"]

        try:
            first = page()
            assert [e["rev"] for e in first] == [3, 2, 1]
            compared.clear()
            ve("do", "text k1 bye")
            assert page()[1:] == first
            assert compared == [4]
            path = folder / "r2.json"
            saved = path.read_bytes()
            path.write_bytes(b"!" * len(saved))
            broken = page()
            assert [e["rev"] for e in broken if "error" in e] == [3, 2]
            path.write_bytes(saved)
            assert page()[1:] == first
            path.unlink()
            gap = page()
            assert gap[1]["parent_rev"] == 1
            assert gap[1]["changes"] == {"texts": "+1", "zooms": "+1"}
        finally:
            server.shutdown()
            thread.join()


def test_stage_log_checks_changed_headers_past_page(ve, tmp_path):
    ve("init", "a")
    ve("do", "text k1 hi")
    ve("do", "zoom k1 2")
    cache = store.HistoryCache()
    assert store.history(tmp_path, limit=1, cache=cache)["total"] == 3
    assert store.history(tmp_path, limit=3, cache=cache) == store.history(tmp_path, limit=3)
    assert store.history(tmp_path, before=3, cache=cache) == store.history(tmp_path, before=3)
    assert store.history(tmp_path, by="absent", cache=cache)["total"] == 0
    assert store.history(tmp_path, limit=1, cache=cache)["total"] == 3
    path = tmp_path / ".ve/history/r1.json"
    path.write_bytes(b'{"rev":1,"extra":' + b"[" * 2000 + b"]" * 2000 + b"}")
    with pytest.raises(RecursionError):
        store.history(tmp_path, limit=1, cache=cache)


@pytest.mark.parametrize(
    "warm, replacement_revs",
    [
        (None, (1, 2)),
        ({"before": 2}, (1, 2)),
        ({"limit": 1}, (1, 2)),
        ({}, (1, 2)),
        ({"before": 2}, (1,)),
    ],
    ids=["cold", "cached-tail", "cached-head", "fully-cached", "missing-head"],
)
def test_stage_log_does_not_mix_histories_after_restore(ve, tmp_path, monkeypatch, warm, replacement_revs):
    ve("init", "a")
    ve("do", "text k1 hi")
    folder = tmp_path / ".ve/history"
    backup = tmp_path / "backup"
    replacement = tmp_path / "replacement"
    replacement.mkdir()
    for rev in replacement_revs:
        doc = store.load(tmp_path, rev)
        store.atomic(replacement / f"r{rev}.json", replace(doc, commit=replace(doc.commit, msg="temporary")))

    scan = store._history_files

    def swap_after_scan(*args):
        result = scan(*args)
        if replacement.exists():
            folder.rename(backup)
            replacement.rename(folder)
        return result

    cache = store.HistoryCache()
    if warm is not None:
        store.history(tmp_path, cache=cache, **warm)
    with monkeypatch.context() as patch:
        patch.setattr(store, "_history_files", swap_after_scan)
        page = store.history(tmp_path, cache=cache)
    assert [(entry["rev"], entry.get("msg")) for entry in page["entries"]] == [(rev, "temporary") for rev in reversed(replacement_revs)]
    folder.rename(replacement)
    backup.rename(folder)
    restored = store.history(tmp_path, cache=cache)
    assert [entry.get("msg", "") for entry in restored["entries"]] == ["", ""]


def test_stage_log_can_read_without_caching_when_identity_check_fails(ve, tmp_path, monkeypatch):
    ve("init", "a")
    expected = store.history(tmp_path)
    cache = store.HistoryCache()

    def unavailable(fd):
        raise OSError("metadata unavailable")

    monkeypatch.setattr(store, "os", SimpleNamespace(**{**vars(os), "fstat": unavailable}))
    assert store.history(tmp_path, cache=cache) == expected
    assert not cache.entries


def test_history_rejects_replacement_pipes_and_accepts_regular_links(ve, tmp_path, monkeypatch):
    ve("init", "a")
    revision = tmp_path / ".ve/history/r1.json"
    original = revision.rename(tmp_path / "saved.json")
    revision.symlink_to(original)
    doc = store.load(tmp_path, 1)
    assert store.history(tmp_path)["entries"][0]["kind"] == "init"
    scan = store._history_files

    def swap(*args):
        result = scan(*args)
        if revision.is_symlink():
            revision.unlink()
            os.mkfifo(revision)
        return result

    def timeout(*_):
        pytest.fail("history blocked opening a pipe")

    previous = signal.signal(signal.SIGALRM, timeout)
    try:
        signal.alarm(2)
        monkeypatch.setattr(store, "_history_files", swap)
        assert store.history(tmp_path, cache=store.HistoryCache())["entries"] == []
        with pytest.raises(Refused, match="regular file"):
            play.load_snapshot(tmp_path, None, 1)
        with pytest.raises(Refused, match="regular file"):
            store.load(tmp_path, 1)
        with pytest.raises(Refused, match="regular file"):
            store.save(tmp_path, doc, doc.commit)
        revision.unlink()
        revision.symlink_to(original)
        assert play.load_snapshot(tmp_path, None, 1).doc.rev == 1
        head = tmp_path / "ve.json"
        head.unlink()
        os.mkfifo(head)
        with pytest.raises(Refused, match="regular file"):
            store.history(tmp_path)
        assert play._stamp(tmp_path) == ("", -1)
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, previous)


def test_corrupt_snapshot_recovery_is_consistent_across_cli_commands(ve, tmp_path):
    ve("init", "a")
    (tmp_path / "ve.json").write_bytes(b"{")
    assert ve("show", "comments", error=True) == ve("show", "status", error=True)


def test_log_uses_one_published_head_during_an_edit(ve, tmp_path, monkeypatch, capsys):
    ve("init", "a")
    first = store.load(tmp_path)
    ve("do", "text k1 hi")
    second = store.load(tmp_path)
    assert first.state != second.state
    # History is written before the head becomes visible. Publish it during the first read.
    head = tmp_path / "ve.json"
    store.atomic(head, first)
    read = store.read_project_bytes
    reads = 0

    def publish(path):
        nonlocal reads
        data = read(path)
        if path == head:
            reads += 1
            if reads == 1:
                store.atomic(head, second)
        return data

    monkeypatch.setattr(store, "read_project_bytes", publish)
    monkeypatch.setattr(sys, "argv", ["ve", "log"])
    assert cli.main() == 0
    payload = json.loads(capsys.readouterr().out)
    assert (payload["rev"], payload["state"]) == (first.rev, first.state)
    assert [entry["rev"] for entry in payload["data"]["entries"]] == [first.rev]
    assert reads == 1
    assert ve("log")["head_rev"] == second.rev
