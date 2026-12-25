"""Metadata commands should not initialize media processing in a fresh interpreter."""

import json
import subprocess
import sys

import pytest

from vedit.v2.core.schema import CommitInfo, ProjectDoc
from vedit.v2.store import save


@pytest.mark.parametrize("args", [("--help",), ("show", "status"), ("log",)])
def test_metadata_startup(tmp_path, args):
    save(tmp_path, ProjectDoc(rev=1), CommitInfo("init", "2025-01-01T00:00:00Z"))
    script = """
import sys
from vedit.v2.cli import main

status = main()
loaded = {"numpy", "PIL", "vedit.v2.render", "vedit.v2.inspect"}.intersection(sys.modules)
assert not loaded, loaded
sys.exit(status)
"""
    result = subprocess.run([sys.executable, "-c", script, *args], cwd=tmp_path, stdout=subprocess.PIPE, check=True)
    assert json.loads(result.stdout)["ok"] is True
