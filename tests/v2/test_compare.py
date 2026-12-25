import json
import sys
from pathlib import Path

import pytest
from PIL import Image

from vedit.v2.cli import main


def _run_ve(monkeypatch, capsys, *args, expect_code: int = 0) -> dict[str, object]:
    monkeypatch.setattr(sys, "argv", ["ve", *map(str, args)])
    code = main()
    out = json.loads(capsys.readouterr().out)
    assert code == expect_code, out
    return out


def test_look_compare_branches_detects_changed_and_same_rows(project, monkeypatch, capsys):
    _run_ve(monkeypatch, capsys, "do", "text 2s 'ALT ONLY' dur=2s", "--alt", "alt")

    res = _run_ve(monkeypatch, capsys, "look", "compare", "main", "alt", "--at", "0.5s,2.5s,5s")
    assert res["ok"] is True
    data = res["data"]
    assert data["total_rows"] == 3
    assert data["left"]["alt"] is None
    assert data["right"]["alt"] == "alt"

    rows = data["rows"]
    assert rows[0]["changed"] is False
    assert rows[0]["changed_pct"] == 0.0
    assert rows[1]["changed"] is True
    assert rows[1]["changed_pct"] > 0.0
    assert rows[2]["changed"] is False
    assert data["changed_rows"] == 1

    sheet = Path(data["path"])
    assert sheet.is_file()
    with Image.open(sheet) as im:
        assert im.format == "PNG"
        assert im.width > 400
        assert im.height > 600


def test_look_compare_revisions_and_single_target_shorthand(project, monkeypatch, capsys):
    res = _run_ve(monkeypatch, capsys, "look", "compare", "r1", "r2", "--at", "0.5s,5s")
    data = res["data"]
    assert data["left"]["rev"] == 1
    assert data["right"]["rev"] == 2
    assert data["rows"][0]["changed"] is True
    assert data["rows"][1]["changed"] is False

    res_single = _run_ve(monkeypatch, capsys, "look", "compare", "r1", "--at", "0.5s")
    assert res_single["data"]["left"]["rev"] == 3
    assert res_single["data"]["right"]["rev"] == 1
    assert res_single["data"]["changed_rows"] == 1

    res_rev_branch = _run_ve(monkeypatch, capsys, "look", "compare", "rev:3:main", "rev:3:alt", "--count", "2")
    assert res_rev_branch["data"]["left"]["label"] == "main (r3)"
    assert res_rev_branch["data"]["right"]["label"] == "alt (r3)"
    assert res_rev_branch["data"]["total_rows"] == 2


def test_look_compare_handles_unequal_durations_and_span(project, monkeypatch, capsys):
    res = _run_ve(monkeypatch, capsys, "look", "compare", "main", "alt", "--at", "0.5s,10.15s")
    rows = res["data"]["rows"]
    assert rows[0]["left_frame"] is not None
    assert rows[0]["right_frame"] is not None
    assert rows[0]["changed"] is False
    assert rows[1]["left_frame"] is not None
    assert rows[1]["right_frame"] is None
    assert rows[1]["changed"] is True
    assert rows[1]["changed_pct"] == 100.0

    res_span = _run_ve(monkeypatch, capsys, "look", "compare", "main", "alt", "--span", "0s-2s", "--count", "3")
    assert res_span["data"]["total_rows"] == 3
    assert res_span["data"]["rows"][0]["at_s"] == pytest.approx(0.0, abs=0.05)


def test_look_compare_mixed_fps_symmetry_and_branch_named_current(project, monkeypatch, capsys):
    # Branch literally named "current" must resolve to that branch, not main.
    _run_ve(monkeypatch, capsys, "do", "version current")
    _run_ve(monkeypatch, capsys, "do", "text 2s 'CURRENT BRANCH' dur=2s", "--alt", "current")
    res_cur = _run_ve(monkeypatch, capsys, "look", "compare", "main", "current", "--at", "2.5s")
    assert res_cur["data"]["right"]["alt"] == "current"
    assert res_cur["data"]["changed_rows"] == 1

    # Equal 1s timelines at 30fps (r1) vs 60fps (modified history r1->30fps, head->60fps) must both stay in range
    # on default sampling and remain symmetric when A/B are swapped.
    for p in (project / ".ve/history/r1.json",):
        doc = json.loads(p.read_text())
        doc["cuts"] = [dict(doc["cuts"][0], end="c0@1s")]
        doc["canvas"]["fps_num"] = 30
        p.write_text(json.dumps(doc))
    head = json.loads((project / "ve.json").read_text())
    head["cuts"] = [dict(head["cuts"][0], end="c0@1s")]
    head["canvas"]["fps_num"] = 60
    (project / "ve.json").write_text(json.dumps(head))

    for extra in (("--count", "4"), ("--span", "0s-1s", "--count", "4"), ("--span", "0-1", "--count", "4")):
        ab = _run_ve(monkeypatch, capsys, "look", "compare", "r1", "main", *extra)["data"]
        ba = _run_ve(monkeypatch, capsys, "look", "compare", "main", "r1", *extra)["data"]
        assert all(r["left_frame"] is not None and r["right_frame"] is not None for r in ab["rows"])
        assert [r["at_s"] for r in ab["rows"]] == [r["at_s"] for r in ba["rows"]]
        assert [r["left_frame"] for r in ab["rows"]] == [r["right_frame"] for r in ba["rows"]]
        assert [r["right_frame"] for r in ab["rows"]] == [r["left_frame"] for r in ba["rows"]]


def test_look_compare_validation_refusals(project, monkeypatch, capsys):
    for bad in (
        ("look", "compare"),
        ("look", "compare", "main", "does-not-exist"),
        ("look", "compare", "main", "r999"),
        ("look", "compare", "main", "rev:1:"),
        ("look", "compare", "main", "r1:"),
        ("look", "compare", "main", "alt", "--at", "inf"),
        ("look", "compare", "main", "alt", "--at", "nan"),
        ("look", "compare", "main", "alt", "--at", "-0.001"),
        ("look", "compare", "main", "alt", "--at", "0s", "--span", "0s-2s"),
        ("look", "compare", "main", "alt", "--at", "0s", "--count", "2"),
        ("look", "compare", "main", "alt", "--count", "0"),
        ("look", "compare", "main", "alt", "--count", "13"),
        ("look", "compare", "main", "alt", "--alt", "alt"),
        ("look", "at", "0s", "--count", "2"),
    ):
        res = _run_ve(monkeypatch, capsys, *bad, expect_code=2)
        assert res["ok"] is False
        assert res["code"] == "REFUSED"

    # Empty timeline refusal
    _run_ve(monkeypatch, capsys, "do", "drop k1", "drop k2")
    res_empty = _run_ve(monkeypatch, capsys, "look", "compare", "main", "main", expect_code=2)
    assert res_empty["ok"] is False
    assert res_empty["code"] == "REFUSED"


def test_equal_compare_tiles_skip_numeric_diff(monkeypatch):
    from vedit.v2 import inspect

    tile = Image.new("RGB", (480, 270), "#123456")
    monkeypatch.setattr(inspect.np, "abs", lambda *_: pytest.fail("equal tiles need no difference array"))
    assert inspect._frame_diff(tile, tile.copy()) == (0.0, 0.0, False)


@pytest.mark.parametrize("channel", range(3))
@pytest.mark.parametrize("delta", [8, 9, 255])
def test_compare_threshold_and_mean(channel, delta):
    from vedit.v2.inspect import _frame_diff

    a = Image.new("RGB", (2, 1))
    b = a.copy()
    pixel = [0, 0, 0]
    pixel[channel] = delta
    b.putpixel((1, 0), tuple(pixel))
    expected = (50.0 if delta > 8 else 0.0, delta / 6 / 255, delta > 8)
    assert _frame_diff(a, b) == _frame_diff(b, a) == expected
