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


@pytest.mark.parametrize("damage", ["missing_stream", "missing_packet", "missing_time", "bad_rate", "uneven"])
def test_chunk_grid_detects_damaged_report(monkeypatch, tmp_path, damage):
    stream = dict(codec_type="video", nb_frames="3", r_frame_rate="30/1", time_base="1/30000")
    times = [{"pts_time": t} for t in ("0.000000", "0.033333", "0.066667")]
    streams = [stream]
    if damage == "missing_stream":
        streams.clear()
    elif damage == "missing_packet":
        times.pop()
    elif damage == "missing_time":
        times[1].clear()
    elif damage == "bad_rate":
        stream["r_frame_rate"] = "0/0"
    else:
        times[1]["pts_time"] = "0.050000"
    raw = msgspec.json.encode(dict(streams=streams, packets=times))
    monkeypatch.setattr(media, "run", lambda _: SimpleNamespace(stdout=raw))
    if damage == "uneven":
        assert probe.video_grid(tmp_path)[1] == (3, True)
    else:
        with pytest.raises(Refused, match="Incomplete packet grid"):
            probe.video_grid(tmp_path)


def test_shuffled_camera_timestamps_against_exact_grid(monkeypatch, tmp_path):
    from random import Random

    rng = Random(261226)
    for num, den in [(24000, 1001), (30000, 1001), (60000, 1001), (30, 1)]:
        stream = probe.Stream("video", r_frame_rate=f"{num}/{den}", time_base="1/90000")
        for _ in range(40):
            start = rng.randint(-500_000, 1_000_000)
            pts = [start + round(Fraction(i * den * 1_000_000, num)) for i in range(rng.randrange(4, 90))]
            pts[rng.randrange(1, len(pts))] += rng.randrange(-18, 19)
            variable = any(abs(Fraction(p - start, 1_000_000) - Fraction(i * den, num)) > Fraction(1, 90000) for i, p in enumerate(pts))
            rng.shuffle(pts)
            packets(monkeypatch, [f"{p / 1_000_000:.6f}" for p in pts])
            assert probe.grid(tmp_path, stream) == (len(pts), variable)


def test_long_grid_does_not_keep_a_dictionary_per_packet(monkeypatch, tmp_path):
    import tracemalloc

    # A dictionary alone costs ~184 bytes on CPython 3.11, before the time string and sorted integers.
    count = 12_000
    packets(monkeypatch, [f"{i / 60:.6f}" for i in range(count)])
    tracemalloc.start()
    try:
        assert probe.grid(tmp_path, probe.Stream("video", r_frame_rate="60", time_base="1/90000")) == (count, False)
        assert tracemalloc.get_traced_memory()[1] < count * 210
    finally:
        tracemalloc.stop()
