"""Byte-range dependencies between scheduled calls."""

import bisect
from collections.abc import Iterator, Sequence
from functools import cache

from ren.ir import Node
from ren.ir.call import buffer_bindings, get_output_slots


class _IntervalPartition:
    """Disjoint byte-intervals over a single buffer base, kept sorted by start.

    Each interval carries a list of unit indices (the writer, or the readers
    since the last write). Overlap queries, region clears, and inserts touch
    only the intervals that actually overlap the accessed range (located by
    bisection) instead of rescanning every interval recorded for the base.
    """

    __slots__ = ("starts", "ends", "ids")

    def __init__(self) -> None:
        self.starts: list[int] = []
        self.ends: list[int] = []
        self.ids: list[list[int]] = []

    def _split_at(self, x: int) -> None:
        """Ensure an interval boundary exists at offset ``x`` (splitting if inside one)."""
        i = bisect.bisect_right(self.starts, x) - 1
        if i >= 0 and self.starts[i] < x < self.ends[i]:
            end = self.ends[i]
            self.ends[i] = x
            self.starts.insert(i + 1, x)
            self.ends.insert(i + 1, end)
            self.ids.insert(i + 1, list(self.ids[i]))

    def overlapping(self, start: int, end: int) -> Iterator[int]:
        """Yield call indices from intervals overlapping ``[start, end)``."""
        # Disjoint + sorted by start => ends ascending; the first interval with
        # end > start is the leftmost that can overlap.
        i = bisect.bisect_right(self.ends, start)
        while i < len(self.starts) and self.starts[i] < end:
            yield from self.ids[i]
            i += 1

    def clear(self, start: int, end: int) -> None:
        """Drop the ``[start, end)`` region, trimming intervals that straddle it."""
        self._split_at(start)
        self._split_at(end)
        lo = bisect.bisect_left(self.starts, start)
        hi = bisect.bisect_left(self.starts, end)
        if hi > lo:
            del self.starts[lo:hi]
            del self.ends[lo:hi]
            del self.ids[lo:hi]

    def assign(self, start: int, end: int, idx: int) -> None:
        """Make ``idx`` the sole owner of ``[start, end)`` (write hazard update)."""
        self.clear(start, end)
        i = bisect.bisect_left(self.starts, start)
        self.starts.insert(i, start)
        self.ends.insert(i, end)
        self.ids.insert(i, [idx])

    def add(self, start: int, end: int, idx: int) -> None:
        """Record ``idx`` as reading every offset in ``[start, end)``, filling gaps."""
        self._split_at(start)
        self._split_at(end)
        i = bisect.bisect_left(self.starts, start)
        cur = start
        while cur < end:
            if i < len(self.starts) and self.starts[i] < end:
                seg_start = self.starts[i]
                if seg_start > cur:
                    self.starts.insert(i, cur)
                    self.ends.insert(i, seg_start)
                    self.ids.insert(i, [idx])
                    i += 1
                self.ids[i].append(idx)
                cur = self.ends[i]
                i += 1
            else:
                self.starts.insert(i, cur)
                self.ends.insert(i, end)
                self.ids.insert(i, [idx])
                cur = end
                i += 1


def compute_deps(calls: Sequence[Node]) -> list[list[int]]:
    """Return the earlier calls each call depends on, in execution order.

    Views of writable storage must share a base node. A write waits for all
    overlapping reads and writes. A read waits for overlapping writes.
    """

    @cache
    def byte_range(src: Node) -> tuple[Node, int, int]:
        base, start = src.buffer_view
        return base, start, start + src.base.size * src.base.dtype.itemsize

    # A read can only conflict with a write to the same base, possibly through a different view.
    written_bases = {byte_range(call.inputs[slot])[0] for call in calls for slot in get_output_slots(call.body)}
    state = {base: (_IntervalPartition(), _IntervalPartition()) for base in written_bases}
    deps: list[list[int]] = []
    for idx, call in enumerate(calls):
        outs = get_output_slots(call.body)
        accesses = []
        waits: set[int] = set()
        for slot, src in buffer_bindings(call):
            base, start, end = byte_range(src)
            if (pair := state.get(base)) is None:
                continue
            writers, readers = pair
            is_write = slot in outs
            waits.update(writers.overlapping(start, end))
            if is_write:
                waits.update(readers.overlapping(start, end))
            accesses.append((writers, readers, start, end, is_write))

        # Read all dependencies first so an in-place call never waits on itself.
        for writers, readers, start, end, is_write in accesses:
            if is_write:
                writers.assign(start, end, idx)
                readers.clear(start, end)
            else:
                readers.add(start, end, idx)
        deps.append(sorted(waits))

    return deps
