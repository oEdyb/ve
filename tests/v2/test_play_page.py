"""The request logic of play.html, run by node against a fake browser."""

import re
import shutil
import subprocess
from pathlib import Path

import pytest

from vedit.v2.play import PAGE

HARNESS = Path(__file__).with_name("play_page.js")
SCENARIOS = re.findall(r"^  async (\w+)\(\)", HARNESS.read_text(), re.M)


@pytest.mark.skipif(not shutil.which("node"), reason="needs node")
@pytest.mark.parametrize("scenario", SCENARIOS)
def test_page(scenario):
    run = subprocess.run(["node", HARNESS, PAGE, scenario], capture_output=True, text=True, timeout=60)
    # The harness only prints this once the scenario has run to its end.
    assert run.returncode == 0 and run.stdout == "ok\n", run.stderr


def test_idle_page_has_no_endless_animation():
    dot = re.search(r"#dot\.on \{[^}]*\}", PAGE.read_text())
    assert dot and "var(--emerald)" in dot[0] and "infinite" not in dot[0]
