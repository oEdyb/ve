from vedit.v2.core.audio import RATE, AppliedEffect, AudioSpan, PlannedAudio
from vedit.v2.core.flow import attenuated
from vedit.v2.core.ops import WordTiming
from vedit.v2.core.schema import Finding, Op, SourceTrack
from vedit.v2.core.timeline import Shot


def plan(seconds, effects):
    shot = Shot("k1", "c0", 0, seconds * 30, 0, seconds, 1, 0, seconds)
    source = SourceTrack("c0", "microphone", "take", duration_s=seconds)
    return PlannedAudio(AudioSpan(shot, source, 0, 0, seconds * RATE, 0, 0), tuple(effects))


def gain(key, start, end, db, *options):
    return AppliedEffect(Op("audio-fx", ("k1", f"gain={db}", *options), key), start, end)


def test_local_gains_skip_unrelated_boundaries():
    comparisons = 0

    class Sample(int):
        def __le__(self, other):
            nonlocal comparisons
            comparisons += 1
            return super().__le__(other)

        def __lt__(self, other):
            nonlocal comparisons
            comparisons += 1
            return super().__lt__(other)

    n = 128
    audio = plan(n, [gain(str(i), Sample(i * RATE), i * RATE + RATE // 10, -24) for i in reversed(range(n))])
    words = [WordTiming(i, i + 0.2, str(i)) for i in range(n)]
    assert list(attenuated(audio, words)) == [
        Finding("MUTED_SPEECH", "advisory", f"k1:{i}", f"Muted (-24dB): {i}", f"remove {i}") for i in range(n)
    ]
    # Allow multiple logarithmic searches per word, but no all-pairs scans.
    assert comparisons < 8 * n * n.bit_length()


def test_overlapping_ramps_and_words_that_jump_back():
    audio = plan(
        3,
        [
            gain("late", RATE, 2 * RATE, -32, "ramp=1s"),
            gain("lift", RATE, 2 * RATE, 8, "ramp=1s"),
            gain("base", 0, 2 * RATE, -12),
        ],
    )
    # At 1s the sum is -36 dB. At 1.8s it is above -24 dB.
    words = [WordTiming(1.5, 1.6, "later"), WordTiming(1, 1.1, "first"), WordTiming(1.8, 1.9, "clear")]
    assert list(attenuated(audio, words)) == [Finding("MUTED_SPEECH", "advisory", "k1:late", "Muted (-36dB): later first", "remove late")]


def test_empty_effect_still_splits_a_ramp_for_level_attribution():
    audio = plan(
        1,
        [
            gain("base", 0, RATE, -40),
            gain("lift", 0, RATE, 12, "ramp=1s"),
            gain("empty", RATE // 2, RATE // 2, -60),
        ],
    )
    # The second interval begins at -40 + 12*cos(pi/4) dB.
    assert list(attenuated(audio, [WordTiming(0, 1, "word")])) == [
        Finding("MUTED_SPEECH", "advisory", "k1:base", "Muted (-31.5147dB): word", "remove base")
    ]
