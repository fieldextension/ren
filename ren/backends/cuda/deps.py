"""Byte-range dependencies between CUDA calls."""

import bisect
from collections import defaultdict
from collections.abc import Iterator, Sequence

from ren.buffer import Buffer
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


def compute_deps(calls: Sequence[Node], buffers: dict[Node, Buffer]) -> list[list[int]]:
    """Return the earlier calls each call depends on, in execution order.

    Track reads and writes by byte range within each base buffer. A write waits
    for overlapping reads and writes. A read waits for overlapping writes.
    """
    # A read can only conflict with a write to the same base, possibly through a different view.
    written_bases = {buffers[call.inputs[slot]].base for call in calls for slot in get_output_slots(call.body)}
    ranges = {src: (buf.base, buf.offset, buf.offset + buf.nbytes) for src, buf in buffers.items() if buf.base in written_bases}
    writers: dict[Buffer, _IntervalPartition] = defaultdict(_IntervalPartition)
    readers: dict[Buffer, _IntervalPartition] = defaultdict(_IntervalPartition)
    deps: list[list[int]] = []
    for idx, call in enumerate(calls):
        accesses = {slot: ranges[src] for slot, src in buffer_bindings(call) if src in ranges}
        outs = get_output_slots(call.body)
        written = (accesses[slot] for slot in outs)
        cur_deps = {dep for base, start, end in accesses.values() for dep in writers[base].overlapping(start, end)}
        cur_deps.update(dep for base, start, end in written for dep in readers[base].overlapping(start, end))

        for slot, (base, start, end) in accesses.items():
            if slot in outs:
                writers[base].assign(start, end, idx)
                readers[base].clear(start, end)
            else:
                readers[base].add(start, end, idx)
        deps.append(sorted(cur_deps))

    return deps
