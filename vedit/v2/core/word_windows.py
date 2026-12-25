"""Half-open transcript windows that keep each word's original position."""

from bisect import bisect_left
from collections.abc import Callable, Iterator
from functools import cache
from itertools import pairwise
from math import isnan

from .ops import WordTiming

Window = Callable[[str, float, float], Iterator[tuple[int, WordTiming]]]


def word_windows(words: dict[str, list[WordTiming]], clock: Callable[[WordTiming], float]) -> Window:
    """Yield (index, word) for words of a source with lo <= clock(word) < hi, in transcript order."""

    @cache
    def stamps(source: str) -> tuple[list[float], list[int] | None]:
        times = [clock(w) for w in words.get(source, [])]
        if all(a <= b for a, b in pairwise(times)):
            return times, None
        # NaN never matches a window and would break the ordering required by bisect.
        order = sorted((i for i, t in enumerate(times) if not isnan(t)), key=times.__getitem__)
        return times, order

    def window(source: str, lo: float, hi: float) -> Iterator[tuple[int, WordTiming]]:
        if not lo < hi:
            return
        rows = words.get(source, [])
        times, order = stamps(source)
        if order is None:
            for i in range(bisect_left(times, lo), bisect_left(times, hi)):
                yield i, rows[i]
            return

        first = bisect_left(order, lo, key=times.__getitem__)
        stop = bisect_left(order, hi, key=times.__getitem__)
        # For broad windows, scan cached times instead of sorting most positions back into transcript order.
        if stop - first > len(times) // 2:
            for i, t in enumerate(times):
                if lo <= t < hi:
                    yield i, rows[i]
        else:
            for i in sorted(order[first:stop]):
                yield i, rows[i]

    return window
