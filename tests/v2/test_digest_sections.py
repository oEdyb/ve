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
