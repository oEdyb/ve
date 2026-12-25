from fractions import Fraction
from types import SimpleNamespace
from unittest.mock import Mock

import msgspec
import pytest

from vedit import media
from vedit.v2 import probe
from vedit.v2.core.schema import Refused


def packets(monkeypatch, times):
    raw = msgspec.json.encode({"packets": [{"pts_time": t} if t is not None else {} for t in times]})
    monkeypatch.setattr(media, "run", lambda _: SimpleNamespace(stdout=raw))


def test_grid_uses_integer_math_for_ffprobe_times(monkeypatch, tmp_path):
    packets(monkeypatch, [f"{i}.000000" for i in reversed(range(100))])
    fraction = Mock(wraps=Fraction)
    monkeypatch.setattr(probe, "Fraction", fraction)
    assert probe.grid(tmp_path, probe.Stream("video", r_frame_rate="1", time_base="1/1000")) == (100, False)
    assert fraction.call_count < 10


@pytest.mark.parametrize("last, variable", [("0.100001", False), ("0.100002", True), ("0.1000011", True)])
def test_grid_microsecond_boundary(monkeypatch, tmp_path, last, variable):
    # Three frames at 30000/1001 span 100100 us. Allow exactly one extra microsecond.
    packets(monkeypatch, ["0.066633", "-0.000100", "0.033267", last])
    stream = probe.Stream("video", r_frame_rate="30000/1001", time_base="1/2000000")
    assert probe.grid(tmp_path, stream) == (4, variable)


@pytest.mark.parametrize("bad", [None, "", "N/A", "0.1.000000", "1.00-001"])
def test_grid_refuses_bad_timestamp(monkeypatch, tmp_path, bad):
    packets(monkeypatch, ["0.000000", bad])
    with pytest.raises(Refused, match="Incomplete packet grid"):
        probe.grid(tmp_path, probe.Stream("video", r_frame_rate="30"))
