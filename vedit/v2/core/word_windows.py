"""Half-open transcript windows that keep each word's original position."""

from bisect import bisect_left
from collections.abc import Callable, Iterator
from functools import cache
from itertools import pairwise

from .ops import WordTiming

Window = Callable[[str, float, float], Iterator[tuple[int, WordTiming]]]


def word_windows(words: dict[str, list[WordTiming]], clock: Callable[[WordTiming], float]) -> Window:
    """Yield (index, word) for words of a source with lo <= clock(word) < hi, in transcript order."""

    @cache
    def stamps(source: str) -> list[float] | None:
        times = [clock(w) for w in words.get(source, [])]
        return times if all(a <= b for a, b in pairwise(times)) else None

    def window(source: str, lo: float, hi: float) -> Iterator[tuple[int, WordTiming]]:
        rows = words.get(source, [])
        times = stamps(source)
        if times is None:
            # Unordered transcripts, or overlapping words whose midpoints go backwards: scan as before.
            yield from ((i, w) for i, w in enumerate(rows) if lo <= clock(w) < hi)
            return
        for i in range(bisect_left(times, lo), bisect_left(times, hi)):
            yield i, rows[i]

    return window
