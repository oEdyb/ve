import json
import sys

import msgspec
import pytest

from vedit.v2 import cli
from vedit.v2.core.schema import CommitInfo, CutItem, ProjectDoc, SourceTrack
from vedit.v2.store import load, save


@pytest.fixture
def ve(tmp_path, monkeypatch, capsys):
    sources = {
        key: SourceTrack(key, role, path, group="c4", duration_s=800)
        for key, role, path in [
            ("c4", "screen", "SECRET.mp4"),
            ("cam", "camera", "face.mp4"),
            ("mic", "microphone", "speech.wav"),
            ("sys", "system", "PRIVATE.wav"),
        ]
    }
    save(
        tmp_path,
        ProjectDoc(
            state="ingested",
            next_id=3,
            sources=sources,
            cuts=(CutItem("k1", "c4", "c4@590s", "c4@593s"), CutItem("k2", "c4", "c4@598s", "c4@600s")),
        ),
        CommitInfo("init", "2026-01-01T00:00:00Z"),
    )
    events = [
        dict(start=593.5, end=597, kind="subtitle", text="IS IT MORNING?", roles=["screen"], confidence=0.96),
        dict(start=592, end=594, kind="subtitle", text="mixed", roles=["camera", "screen"]),
        dict(start=591, end=592, kind="subtitle", text="kept", roles=["camera"]),
    ]
    events.extend(dict(start=594, end=595, kind="reaction", text=f"reaction {i}", roles=["camera"]) for i in range(7))
    (tmp_path / "events.json").write_text(
        json.dumps(dict(v=1, clock="take_seconds", producer="test/1", source_sha256="hash", events=events))
    )
    (tmp_path / "words.json").write_text(
        json.dumps(
            dict(words=[dict(startSec=s, endSec=s + 0.1, text=w) for s, w in [(591, "yes"), (594, "no"), (598.5, "back"), (599, "again")]])
        )
    )

    def invoke(*args, fail=False):
        before = load(tmp_path)
        monkeypatch.setattr(sys, "argv", ["ve", "-C", str(tmp_path), *args])
        status = cli.main()
        payload = json.loads(capsys.readouterr().out)
        assert status == (2 if fail else 0), payload
        if fail:
            assert load(tmp_path) == before
        return payload

    return invoke


def test_legacy():
    d = msgspec.json.decode(b'{"sources":{"x":{"id":"x","role":"screen","path":"x"}}}', type=ProjectDoc)
    assert d.sections == d.beats == () and d.sources["x"].index_path is None


def test_section_scope(ve):
    ve("do", "section one k1", "section both k1-k2", "section slate f0-f30", "section raw raw=c4@1s-2s")
    ve("do", 'section one k1 title="First cut"')
    ve("do", "zoom k1 2", "--scope", "section:one")
    for op, section in [("zoom k2 3", "one"), ("drop k1", "one"), ("zoom k1 3", "missing"), ("zoom k1 3", "raw")]:
        ve("do", op, "--scope", f"section:{section}", fail=True)
    ve("do", "skip k1 c4@591s c4@592s", "skip k2 c4@598.5s c4@599s")
    one, both, *_ = ve("show", "sections")["data"]["sections"]
    assert one["title"] == "First cut" and one["spans"] == ["k1-k3"]
    assert both["spans"] == ["k1-k4"]
    ve("do", "remove section:one")
    ve("review", "section", "one", fail=True)


@pytest.mark.parametrize(
    "op",
    [
        "section bad! k1",
        "section x raw=c4@2s-1s",
        "section x raw=c4@1s-2s:fake",
        "section x raw=c9@1s-2s",
        "beat c4@1s hi after=b4",
        "beat c4@1s hi role=joke",
    ],
)
def test_invalid(ve, op):
    ve("do", op, fail=True)


def test_beats(ve):
    ve("do", "version edit")
    ve(
        "do",
        'beat c4@594s-c4@596s "lost setup" role=setup',
        "beat c4@591s answer role=payoff after=edit:b1",
        "--alt",
        "edit",
        "--by",
        "bob",
    )
    ve("do", "beat c4@592s-c4@594s half")
    result = ve("do", "promote edit")
    assert {f["code"] for f in result["findings"]} >= {"BEAT_LOST", "PAYOFF_WITHOUT_SETUP"}
    rows = ve("show", "beats")["data"]["beats"]
    assert rows[0]["retained"] and rows[2]["after"] == "b2" and not rows[2]["setup_retained"] and rows[2]["by"] == "bob"
    result = ve("do", "accept BEAT_LOST b2", "accept PAYOFF_WITHOUT_SETUP b3")
    assert not any(f["at"] in ("b2", "b3") for f in result["findings"])
    ve("do", "remove b2")
    assert len(ve("show", "beats")["data"]["beats"]) == 2


def test_index(ve, tmp_path):
    ve("do", "index c4 words.json", fail=True)
    ve("do", "index c4 events.json", "words c4 words.json")
    assert load(tmp_path).sources["c4"].index_path == str(tmp_path / "events.json")
    data = ve("show", "index", "--unused", "--kind", "subtitle", "--source", "c4", "--search", "morning", "--span", "c4@593s-598s")["data"]
    assert data["total"] == data["unused_total"] == 1
    hit = data["events"][0]
    assert hit["text"] == "IS IT MORNING?" and hit["pin"] == "c4@593.50s-c4@597.00s" and hit["nearest_join"] == "j1"
    assert "no" in hit["context"]
    data = ve("show", "index", "--limit", "2")["data"]
    assert data["truncated"] and [e["overlap"] for e in data["events"]] == [1, 0.5]


def test_review(ve, tmp_path):
    ve(
        "do",
        "index c4 events.json",
        "words c4 words.json",
        'section test k1 k2 raw=c4@591s-599s:camera,microphone raw=c4@600s-602s:camera,microphone promise="The answer"',
        "section slate 0s-1s",
        "beat c4@594s-c4@595s lost",
    )
    (tmp_path / ".ve/comments.json").write_text(
        json.dumps(dict(next_id=2, items=[dict(id="n1", frame=30, time_s=1, text="please trim", by="local")]))
    )
    compact = ve("review", "section", "test")["data"]
    assert len(compact["decisions"]) == 5 and "transcript" not in compact["sources"][0]
    assert compact["comments"][0]["text"] == "please trim"
    full = ve("review", "section", "test", "--full", "--pack", "--limit", "20")
    first, second = full["data"]["sources"]
    assert first["omitted"] == [dict(start_s=593, end_s=598)] and second["omitted"] == [dict(start_s=600, end_s=602)]
    assert [line[0] for line in first["transcript"]] == ["+", "-", "+"]
    assert "again" not in " ".join(first["transcript"])  # midpoint 599.05 is outside [591, 599)
    assert first["redacted_roles"] == ["screen", "system"]
    assert ve("review", "section", "slate")["data"]["duration_s"] == 1
    folder = tmp_path / ".ve/review/test"
    assert set((folder / "sources.txt").read_text().splitlines()) == {"face.mp4", "speech.wav"}
    digest = ve("show", "digest")
    assert digest == ve("review")
    assert digest["data"]["sections"][0]["beats"]["lost"] == 1
    for value in (json.dumps(full), json.dumps(digest), (folder / "packet.json").read_text(), json.dumps(ve("show", "index"))):
        assert all(secret not in value for secret in ("SECRET.mp4", "PRIVATE.wav", "IS IT MORNING?", "mixed"))


def test_tools(ve, tmp_path, monkeypatch):
    folder = tmp_path / ".ve/tools"
    folder.mkdir()
    prefix = """from vedit.v2.tools.registry import ToolSpec, Result, Finding, Op
def run(ctx,p):
    s=ctx.services
    assert s.words() is s.words() and s.joins() is s.joins() and s.planned_audio() is s.planned_audio()
    assert s.sections()==s.beats()==() and s.cache_dir().is_dir()
"""
    for name, kind, body in [
        ("audit", "check", 'return Result({}, findings=(Finding("AUDIT","advisory","k1","ok",""),))'),
        ("future", "check", "return None"),
        ("typo", "Check", "return None"),
        ("attach", "analyzer", 'return Result({},ops=(Op("index",("c4","events.json")),))'),
        ("mutate", "check", 'return Result({},ops=(Op("drop",("k1",)),))'),
        (
            "read",
            "analyzer",
            'assert s.indexes() is s.indexes() and "c4" in s.indexes(); return Result({"count":1},artifacts={"index":"events.json"})',
        ),
    ]:
        (folder / f"{name}.py").write_text(
            prefix + "    " + body + f'\nTOOL=ToolSpec("{name}","test",{{}},run,kind="{kind}",api_version={99 if name == "future" else 1})'
        )
    trust = "--trust-project-tools"
    tools = ve("tools", trust)
    assert any(f["code"] == "BROKEN_TOOL" and "typo.py" in f["at"] for f in tools["findings"])
    assert any(f["code"] == "BROKEN_TOOL" for f in tools["findings"])
    assert any(t["name"] == "audit" and t["kind"] == "check" and t["api_version"] == 1 for t in tools["data"]["tools"])
    calls = []
    loader = cli.read_indexes
    monkeypatch.setattr(cli, "read_indexes", lambda doc: calls.append(1) or loader(doc))
    rev = load(tmp_path).rev
    assert any(f["code"] == "AUDIT" for f in ve("run", "audit", trust)["findings"])
    ve("run", "mutate", trust, fail=True)
    assert load(tmp_path).rev == rev and not calls
    ve("run", "attach", trust)
    assert load(tmp_path).sources["c4"].index_path
    assert ve("run", "read", trust)["data"]["artifacts"] == {"index": "events.json"}
    assert calls == [1] and load(tmp_path).rev == rev + 1


def test_repeated_footage_and_word_points(ve):
    ve(
        "do",
        "words c4 words.json",
        "keep c4@590s-c4@593s",
        "beat c4@590s-c4@598s repeated",
        "beat c4.0 start",
        "beat c4.1 missing",
        "beat c4@593s boundary",
    )
    # Two copies of [590,593) cover only 3 of 8 seconds. The shot end is exclusive.
    assert [b["retained"] for b in ve("show", "beats")["data"]["beats"]] == [False, True, False, False]


def test_index_validation_and_group_privacy(ve, tmp_path):
    path = tmp_path / "events.json"
    manifest = json.loads(path.read_text())
    for bad in (dict(v=2), dict(clock="frames"), dict(events=[dict(start=3, end=2, kind="bad")])):
        (tmp_path / "bad.json").write_text(json.dumps(manifest | bad))
        ve("do", "index c4 bad.json", fail=True)
    ve("do", "index sys events.json", "section private k1 raw=c4@594s-596s:camera,microphone")
    assert "IS IT MORNING?" not in json.dumps(ve("show", "digest"))
    assert "IS IT MORNING?" not in json.dumps(ve("show", "index"))


def test_private_words_and_plugin_index(ve, tmp_path):
    from vedit.v2.core.index import IndexEvent, allowed_event
    from vedit.v2.ingest import read_index
    from vedit.v2.snapshot import absolute_sources

    assert not allowed_event(IndexEvent(591, 592, "subtitle"), ("camera", "microphone"))
    path = tmp_path / "events.json"
    payload = json.loads(path.read_text())
    payload["events"].append(dict(start=591, end=592, kind="secret"))
    path.write_text(json.dumps(payload))
    assert read_index(path).events[-1].roles == ("screen",)
    ve("do", "index c4 events.json", "words c4 words.json", "section cam k1 raw=c4@590s-600s:camera")
    assert not ve("review", "section", "cam", "--full")["data"]["sources"][0]["transcript"]
    rows = ve("show", "index")["data"]["events"]
    assert rows and all(not row["context"] and row["roles"] == ["camera"] for row in rows)
    folder = tmp_path / ".ve/tools"
    folder.mkdir()
    (folder / "safe.py").write_text("""from vedit.v2.tools.registry import ToolSpec,Result
def run(ctx,p):
    return Result({"roles":[e.roles for e in ctx.services.indexes()["c4"].events]})
TOOL=ToolSpec("safe","test",{},run,kind="check")
""")
    assert ve("run", "safe", "--trust-project-tools")["data"]["roles"] == [["camera"]] * 8
    doc = ProjectDoc(sources={"s": SourceTrack("s", "screen", "video", index_path="events.json")})
    assert absolute_sources(doc, tmp_path).sources["s"].index_path == str(path)


def test_section_endpoints(ve):
    ve("do", "keep c4@610s c4@611s", "section both k1-k3 k1", "section tail k2-k3", "section bad k99")
    assert any(f["code"] == "SECTION_DRIFT" and f["at"] == "bad" for f in ve("show", "findings")["data"]["findings"])
    ve("do", "drop k1")
    assert ve("show", "sections")["data"]["sections"][0]["spans"] == ["k2-k3"]
    ve("do", "move k3 0")
    # k3 now precedes k2, so neither k2-k3 range can contribute frames.
    assert ve("review", "section", "both")["data"]["duration_s"] == 0
    assert {f["at"] for f in ve("show", "findings")["data"]["findings"] if f["code"] == "SECTION_DRIFT"} == {"both", "tail", "bad"}
    ve("do", "drop k3")
    assert ve("show", "sections")["data"]["sections"][1]["spans"] == ["k2"]


def test_review_uses_half_open_gaps_in_transcript_order(ve, tmp_path):
    entries = [(598, "back"), (593, "out"), (592, "first"), (600, "outside")]
    (tmp_path / "words.json").write_text(json.dumps(dict(words=[dict(startSec=s - 0.25, endSec=s + 0.25, text=w) for s, w in entries])))
    ve("do", "words c4 words.json", "section take raw=c4@592s-600s raw=c4@597s-600s")
    data = ve("review", "section", "take", "--full")["data"]
    first, second = data["sources"]
    assert first["transcript"] == ["+ 598.00s back", "- 593.00s out", "+ 592.00s first"]
    assert second["transcript"] == ["+ 598.00s back"]
    assert data["decisions"] == [dict(code="OMITTED_CONTINUATION", op='ve do "keep c4@593.00s-c4@598.00s"')]
