import hashlib
import wave

import pytest

from vedit import media
from vedit.v2 import probe
from vedit.v2.cache import Cache
from vedit.v2.core.schema import SourceTrack


def pcm(path, channels, rate, frames):
    with wave.open(str(path), "wb") as w:
        w.setparams((channels, 2, rate, 0, "NONE", ""))
        w.writeframes(b"\x01\x00" * channels * frames)


@pytest.mark.parametrize("channels,rate,frames", [(1, 48000, 48003), (2, 44100, 44117)])
def test_pcm_track_without_external_probe(tmp_path, monkeypatch, channels, rate, frames):
    path = tmp_path / "voice.wav"
    pcm(path, channels, rate, frames)
    duration = float(probe.probe(path).format["duration"])
    if rate == 48000:
        assert duration == 1.000063  # 1.0000625 seconds, rounded up at half a microsecond
    monkeypatch.setattr(probe, "probe", lambda _: pytest.fail("unnecessary ffprobe"))
    assert probe.track(Cache(tmp_path), path, "mic", "microphone", -0.5, "c1") == SourceTrack(
        "mic",
        "microphone",
        str(path),
        offset_s=-0.5,
        duration_s=duration,
        sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        group="c1",
        audio=True,
    )


def test_ffmpeg_pcm_with_encoder_tag(tmp_path, monkeypatch):
    path = tmp_path / "voice.wav"
    media.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "sine=d=1:r=48000", "-c:a", "pcm_s16le", path])
    monkeypatch.setattr(probe, "probe", lambda _: pytest.fail("unnecessary ffprobe"))
    assert probe.track(Cache(tmp_path), path, "mic", "microphone").duration_s == 1


@pytest.mark.parametrize("damage", ["truncated", "extra", "alignment", "codec", "rate", "partial", "empty", "bad_tag"])
def test_uncertain_wav_uses_probe(tmp_path, monkeypatch, damage):
    path = tmp_path / "voice.wav"
    pcm(path, 1, 48000, 48000)
    data = bytearray(path.read_bytes())
    if damage == "truncated":
        del data[-100:]
    elif damage == "extra":
        data.extend(b"extra")
    elif damage == "alignment":
        data[32] = 4
    elif damage == "codec":
        data[20] = 3
    elif damage == "rate":
        data[24:28] = bytes(4)
    elif damage == "bad_tag":
        data[36:36] = b"LIST" + (18).to_bytes(4, "little") + b"INFOISFT" + (999).to_bytes(4, "little") + b"Lavf1\0"
        data[4:8] = (len(data) - 8).to_bytes(4, "little")
    else:
        length = 45 if damage == "partial" else 44
        del data[length:]
        data[4:8] = (len(data) - 8).to_bytes(4, "little")
        data[40:44] = (len(data) - 44).to_bytes(4, "little")
    path.write_bytes(data)
    monkeypatch.setattr(probe, "probe", lambda _: probe.Info([probe.Stream("audio")], {"duration": "7.125"}))
    assert probe.track(Cache(tmp_path), path, "mic", "microphone").duration_s == 7.125
