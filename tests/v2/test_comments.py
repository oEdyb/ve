import http.client
import json
import sys
from concurrent.futures import ThreadPoolExecutor

import pytest
from msgspec.structs import replace
from PIL import Image

from vedit.v2 import comments
from vedit.v2.cli import main
from vedit.v2.core import comments as core
from vedit.v2.core.schema import Conflict, ProjectDoc, Refused
from vedit.v2.core.timeline import CompiledTimeline, Shot, WordTiming
from vedit.v2.play import comment_snapshot, stage_state

shot = Shot("k1", "c0", 0, 90, 1, 7, 2, 1, 7)
timeline = CompiledTimeline(ProjectDoc(), (shot,), (), ())
words = {"c0": [WordTiming(3, 3.5, "hello")]}


def add(book=None, frame=30, **kw):
    return core.add_comment(book or core.CommentBook(), timeline, words, "abc", frame, " hey ", "local", "now", **kw)


def test_anchor():
    _, c = add()
    assert (c.text, c.cut_id, c.source_anchor, c.word_pin) == ("hey", "k1", "c0@3s", "c0.0")
    trimmed = replace(shot, start_s=2)
    result = core.project_comment(c, replace(timeline, shots=(trimmed,)), words)
    assert result["now"] == dict(frame=15, time_s=0.5, cut="k1", stale=False)
    assert result["words"] == "hello"
    assert core.position(c, replace(timeline, shots=(replace(trimmed, id="k2"), shot))) == (30, 1, "k1", False)
    assert core.position(c, replace(timeline, shots=(replace(trimmed, id="k2"),))) == (15, 0.5, "k2", False)
    assert core.position(c, replace(timeline, shots=())) == (30, 1, None, True)


def test_mutations():
    b, c = add()
    b, c = core.resolve_comment(b, c.id, "me", "then", "done", 1)
    with pytest.raises(Conflict):
        core.reply_comment(b, c.id, "ok", "me", "now", 1)
    b, c = core.reply_comment(b, c.id, "ok", "me", "now", 2)
    assert c.status == "open" and not c.resolution and c.resolved_at is None and c.replies[0].text == "ok"
    b, c = core.resolve_comment(b, c.id, "me", "then")
    b, c = core.reopen_comment(b, c.id)
    assert c.status == "open"
    b, c = core.delete_comment(b, c.id)
    with pytest.raises(Refused):
        core.reply_comment(b, c.id, "ok", "me", "now")
    b, second = add(b)
    assert second.id == "n2"
    b, c = core.reopen_comment(b, c.id)
    assert c.status == "open" and c.version == 7 and b.generation == 8


@pytest.mark.parametrize("kw", [dict(frame=-1), dict(frame=90), *[dict(x=x, y=0) for x in (-0.1, 1.1, float("inf"), float("nan"))]])
def test_invalid(kw):
    with pytest.raises(Refused):
        add(**kw)


def test_sidecar(tmp_path):
    with ThreadPoolExecutor(8) as pool:
        ids = list(pool.map(lambda i: comments.create_comment(tmp_path, timeline, words, "abc", i, "hi", "tester")[1].id, range(32)))
    assert len(set(ids)) == len(comments.load_book(tmp_path).items) == 32
    assert not (tmp_path / ".ve/lock").exists()
    for data in ("{", '{"v":2}'):
        (tmp_path / ".ve/comments.json").write_text(data)
        with pytest.raises(Refused):
            comments.load_book(tmp_path)
        assert comments.book_generation(tmp_path) == 0


def test_cli(project, monkeypatch, capsys):
    def ve(*args):
        monkeypatch.setattr(sys, "argv", ["ve", *args])
        code = main()
        result = json.loads(capsys.readouterr().out)
        assert code == 0, result
        return result["data"]

    raw = (project / "ve.json").read_bytes()
    snap, t, _ = comment_snapshot(project, None, None)
    ve("comment", "add", "f10", "ring", "--xy", "0.5,0.5")
    ve("comment", "add", "1s", "plain")
    assert ve("show", "status")["comments_open"] == 2
    assert ve("show", "comments", "open", "--limit", "1")["truncated"]
    assert ve("show", "comments", "n1")["comments"][0]["active"][0]["label"] == "Hello"
    result = ve("look", "at", "n1")
    assert result["frame"] == 10 and result["path"].endswith("at-n1.png")
    with Image.open(result["path"]) as im:
        assert im.getpixel((round(im.width / 2) + 12, round(im.height / 2)))[:3] == (0, 255, 255)
    ve("comment", "resolve", "n1", "fixed", "--if-version", "1")
    assert ve("show", "comments", "resolved")["total"] == 1
    ve("comment", "reopen", "n1")
    ve("comment", "reply", "n1", "again", "--by", "bob")
    assert ve("show", "comments", "all")["total"] == 2
    assert raw == (project / "ve.json").read_bytes() and snap.fp == comment_snapshot(project, None, None)[0].fp
    ve("undo")
    assert ve("show", "comments")["total"] == 2
    media = project / t.doc.sources["c0"].media
    media.rename(project / "offline.mp4")
    assert ve("show", "comments")["comments"][0]["now"] is None
    ve("comment", "resolve", "n2")
    ve("comment", "reply", "n2", "again")


def test_api(server, project):
    def request(method="POST", path="", body=None, status=200, **headers):
        conn = http.client.HTTPConnection(*server.server_address, timeout=10)
        try:
            conn.request(
                method,
                "/api/comments" + path,
                json.dumps(body) if body is not None else None,
                {"Content-Type": "application/json", **headers},
            )
            res = conn.getresponse()
            data = json.loads(res.read())
            assert res.status == status, data
            if status >= 400:
                assert data["error"] and data["fix"]
            return data
        finally:
            conn.close()

    payload = dict(frame=3, text="hi")
    request(body=payload, status=403, Origin="https://evil.example")
    request(body=payload, status=403, Host="evil.example")
    request(body=payload, status=415, **{"Content-Type": "text/plain"})
    request(body=dict(payload, extra=1), status=400)
    request(body=dict(payload, text="a" * 16500), status=413)
    for extra in [dict(frame=309), dict(x=0, y=2), dict(text=" "), dict(text="bad\r")]:
        request(body={**payload, **extra}, status=400)
    assert request(body=dict(payload, fp="000000000000"), status=409)["code"] == "STALE_TARGET"
    request("POST", "/n99/reply", dict(text="ok"), 404)
    conn = http.client.HTTPConnection(*server.server_address, timeout=5)
    conn.request("GET", "/events")
    stream = conn.getresponse()
    assert stream.readline() == b"event: rev\n"
    assert json.loads(stream.readline()[6:])["comments_generation"] == 0
    assert stream.readline() == b"\n"
    c = request(body=payload, status=201)["comment"]
    assert c["now"]["frame"] == 3 and c["active"] and c["look"] == "ve look at n1"
    assert stream.readline() == b"event: comments\n"
    assert json.loads(stream.readline()[6:]) == dict(generation=1)
    stream.close()
    conn.close()
    assert stage_state(project)["comments_open"] == 1
    assert request("GET")["comments"] == [c]
    request("PATCH", "/n1", dict(status="resolved", version=1))
    request("POST", "/n1/reply", dict(text="ok", version=1), 409)
    assert request("POST", "/n1/reply", dict(text="ok", version=2))["comment"]["status"] == "open"
    request("DELETE", "/n1", status=409, **{"If-Match": "2"})
    assert request("DELETE", "/n1", **{"If-Match": '"3"'})["deleted"] == "n1"
    assert request("GET", "?status=all")["total"] == 0
    request("PATCH", "/n1", dict(status="open"))
    request(body=dict(payload, alt="alt", rev=3), status=201)
    assert request("GET", "?alt=alt&rev=3")["comments"][0]["id"] == "n2"
    assert request("GET", "?alt=main")["total"] == 1
    resolved = request("PATCH", "/n1", dict(status="resolved", by="bob", resolution="done"))["comment"]
    request("DELETE", "/n1")
    restored = request("PATCH", "/n1", dict(status="restore"))["comment"]
    for field in ("status", "resolved_by", "resolved_at", "resolution"):
        assert restored[field] == resolved[field]


def test_branch_review(project, monkeypatch, capsys):
    def ve(*args, error=False):
        monkeypatch.setattr(sys, "argv", ["ve", *args])
        code = main()
        result = json.loads(capsys.readouterr().out)
        assert code == (2 if error else 0), result
        return result if error else result["data"]

    ve("do", "text 2s Branch dur=1s", "--alt", "alt")
    ve("comment", "add", "2s", "branch", "--alt", "alt")
    ve("comment", "add", "2s", "main", "--alt", "main")
    c = ve("show", "comments", "n1")["comments"][0]
    assert c["look"] == "ve look at n1 --alt alt" and c["active"][0]["label"] == "Branch"
    assert ve("look", "at", "n1")["frame"] == 60
    for cmd in (("look", "at"), ("show", "comments")):
        assert "belongs to alt" in ve(*cmd, "n1", "--alt", "main", error=True)["error"]
    assert ve("show", "comments")["total"] == ve("show", "status", "--alt", "main")["comments_open"] == 2
    for branch, cid in (("main", "n2"), ("alt", "n1")):
        assert [c["id"] for c in ve("show", "comments", "--alt", branch)["comments"]] == [cid]
    page = ve("show", "comments", "--limit", "1")
    assert page["total"] == 2 and page["truncated"] and page["comments"][0]["id"] == "n2"


def test_corrupt_status(project, monkeypatch, capsys):
    (project / ".ve/comments.json").write_text("{")
    monkeypatch.setattr(sys, "argv", ["ve", "show", "status"])
    assert main() == 0
    payload = json.loads(capsys.readouterr().out)
    state = stage_state(project)
    assert payload["data"]["comments_open"] is state["comments_open"] is None
    for result in (payload, state):
        assert any(f["code"] == "CORRUPT_COMMENTS" and f["sev"] == "advisory" for f in result["findings"])


def test_position_uses_original_cut_without_rescanning_others():
    _, c = add()

    class Shots(tuple):
        def __iter__(self):
            pytest.fail("Scanned all cuts despite a matching indexed anchor")

    t = replace(timeline, shots=Shots((replace(shot, id="other"), shot)))
    assert t.shot_by_id["k1"] == shot
    assert core.position(c, t) == (30, 1, "k1", False)


def test_position_prefers_later_duplicate_when_first_no_longer_covers_anchor():
    _, c = add()
    earlier = replace(shot, id="other")
    trimmed = replace(shot, start_s=4)
    t = replace(timeline, shots=(earlier, trimmed, replace(shot, start_frame=90, end_frame=180)))
    assert core.position(c, t) == (120, 4, "k1", False)
    assert core.position(c, replace(t, shots=(earlier, trimmed))) == (30, 1, "other", False)
