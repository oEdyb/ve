from msgspec.structs import replace

from tests.v2.test_scaling import make, opcodes
from vedit.v2.core.comments import Comment
from vedit.v2.core.review import digest, review_section
from vedit.v2.core.schema import Finding, Section
from vedit.v2.core.timeline import compile_timeline


def test_digest_does_not_scan_the_timeline_for_every_short_section():
    def work(n):
        sections = tuple(Section(f"s{i}", spans=(f"k{i}",)) for i in range(1, n + 1))
        timeline = compile_timeline(replace(make([30] * n), sections=sections), {})
        assert not timeline.findings
        return opcodes(lambda: digest(timeline, {}, {}, []))

    assert work(160) < 7 * work(40)


def test_disjoint_spans_count_shots_by_position_and_joins_strictly_inside():
    sections = (
        Section("parts", spans=("f60-f90", "f0-f10", "f20-f36", "f35-f40")),
        Section("middle", spans=("f30-f60",)),
    )
    t = compile_timeline(replace(make([30] * 3), sections=sections), {})
    shots = tuple(replace(s, id=name) for s, name in zip(t.shots, ("k1", "alt:k2", "k1"), strict=True))
    findings = tuple(Finding("BROKEN_THOUGHT", "advisory", at, at, "") for at in ("j1", "j2", "k1", "alt:k2:mic", "alt:k2:mic"))
    t = replace(t, shots=shots, findings=findings)
    comments = [Comment(id=f"n{i}", frame=i, time_s=i / 30, text="note", by="test") for i in (10, 20, 30, 40, 60)]
    parts, middle = digest(t, {}, {}, comments)["sections"]
    assert [(s["cuts"], s["issue_count"], s["open_comments"]) for s in (parts, middle)] == [(3, 4, 3), (1, 2, 2)]
    review = review_section(t, "parts", {}, {}, comments)
    assert review["cuts"] == ["k1", "alt:k2", "k1"]
    assert review["join_issues"] == [findings[0]]
    assert [c["frame"] for c in review["comments"]] == [20, 30, 60]


def test_repeated_section_names_use_first_spans_but_keep_each_title():
    sections = (Section("same", title="First", spans=("k1",)), Section("same", title="Second", spans=("k1-k2",)))
    t = compile_timeline(replace(make([30, 30]), sections=sections), {})
    assert [(s["title"], s["cuts"]) for s in digest(t, {}, {}, [])["sections"]] == [("First", 1), ("Second", 1)]


def test_digest_indexes_short_shot_warnings_once_across_sections():
    def work(n):
        sections = tuple(Section(f"s{i}", spans=(f"k{i}",)) for i in range(1, n + 1))
        t = compile_timeline(replace(make([12] * n), sections=sections), {})
        assert [row["issue_count"] for row in digest(t, {}, {}, [])["sections"]] == [1] * n
        return opcodes(lambda: digest(t, {}, {}, []))

    assert work(120) < 7 * work(30)


def test_digest_counts_each_finding_once_even_when_multiple_cut_ids_match():
    section = Section("both", spans=("f0-f60",))
    t = compile_timeline(replace(make([30, 30]), sections=(section, Section("second", spans=("f30-f60",)))), {})
    shots = (t.shots[0], replace(t.shots[1], id="k1:k2"))
    findings = tuple(Finding("MUTED_SPEECH", "advisory", at, at, "") for at in ("k1:k2", "k1:k2:fx", "k1:k2:fx", "j1:fx"))
    t = replace(t, shots=shots, findings=findings)
    assert [row["issue_count"] for row in digest(t, {}, {}, [])["sections"]] == [3, 3]


def test_digest_does_not_copy_every_prefix_of_a_saved_cut_id(tmp_path):
    import tracemalloc

    import msgspec

    from vedit.v2.store import decode_project

    doc = make([12, 12])
    sections = (Section("first", spans=("f0-f12",)), Section("second", spans=("f12-f24",)))
    cuts = (doc.cuts[0], replace(doc.cuts[1], id="k1" + ":" * 2048))
    raw = msgspec.json.encode(replace(doc, cuts=cuts, sections=sections))
    t = compile_timeline(decode_project(raw, tmp_path / "ve.json", None), {})
    tracemalloc.start()
    try:
        rows = digest(t, {}, {}, [])["sections"]
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert [row["issue_count"] for row in rows] == [2, 1]
    assert peak < 512 * 1024


def test_digest_does_not_visit_nested_findings_for_every_ancestor():
    def work(n):
        sections = tuple(Section(name, spans=(f"f0-f{30 * n}",)) for name in ("all", "again"))
        t = compile_timeline(replace(make([30] * n), sections=sections), {})
        shots = tuple(replace(s, id="a" + ":b" * i) for i, s in enumerate(t.shots))
        findings = tuple(Finding("SHORT_SHOT", "advisory", s.id, "", "") for s in shots)
        t = replace(t, shots=shots, findings=(*findings, Finding("SHORT_SHOT", "advisory", "other", "", "")))
        assert [row["issue_count"] for row in digest(t, {}, {}, [])["sections"]] == [n, n]
        return opcodes(lambda: digest(t, {}, {}, []))

    assert work(120) < 7 * work(30)


def test_digest_does_not_copy_long_cut_ids_for_unrelated_nested_findings():
    import tracemalloc

    sections = tuple(Section(f"s{i}", spans=("f0-f30",)) for i in range(10))
    t = compile_timeline(replace(make([30]), sections=sections), {})
    findings = tuple(Finding("MUTED_SPEECH", "advisory", at, "", "") for at in ("k1:mic", "k2:mic"))
    t = replace(t, shots=(replace(t.shots[0], id="a" * 1_000_000),), findings=findings)
    tracemalloc.start()
    try:
        rows = digest(t, {}, {}, [])["sections"]
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert [row["issue_count"] for row in rows] == [0] * 10
    assert peak < 512 * 1024
