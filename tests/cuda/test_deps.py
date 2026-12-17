from collections.abc import Sequence

from ren.backends.cuda.deps import compute_deps
from ren.buffer import Buffer
from ren.dtype import dtypes
from ren.ir import Node, Op


def _buf(size: int, *, offset: int = 0, base: Buffer | None = None) -> Buffer:
    return base.view(size, offset) if base is not None else Buffer("python", size)


def _call(op: Op, bufs: list[Buffer], writes: tuple[int, ...] = (0,)) -> Node:
    args = tuple(Node.from_buffer(buf, dtypes.uint8) for buf in bufs)
    body = Node.sink(*(Node.param(i, args[i]).store(Node.const(0, args[i].dtype)) for i in writes)) if op is Op.SINK else Node(op)
    return Node(Op.CALL, src=(body, *args))


def _deps(calls: Sequence[Node]) -> list[list[int]]:
    return compute_deps(calls, {src: src.buffer for call in calls for src in call.inputs})


def test_compute_deps_tracks_every_output():
    x, a, b, y = [_buf(8) for _ in range(4)]
    calls = [
        _call(Op.SINK, [a, x, b], (0, 2)),
        _call(Op.SINK, [y, b]),
    ]

    assert _deps(calls) == [[], [0]]


def test_compute_deps_ignores_disjoint_views_of_same_arena():
    arena = _buf(256)
    left = _buf(64, offset=0, base=arena)
    right = _buf(64, offset=128, base=arena)
    src = _buf(64)

    deps = _deps([
        _call(Op.COPY, [left, src]),
        _call(Op.SINK, [right, src]),
    ])

    assert deps == [[], []]


def test_compute_deps_tracks_overlapping_views_of_same_arena():
    arena = _buf(256)
    written = _buf(96, offset=32, base=arena)
    read = _buf(96, offset=64, base=arena)
    src = _buf(96)

    deps = _deps([
        _call(Op.COPY, [written, src]),
        _call(Op.SINK, [read, src]),
    ])

    assert deps == [[], [0]]


def test_compute_deps_keeps_unoverwritten_read_ranges():
    arena = _buf(256)
    full = _buf(128, offset=0, base=arena)
    left = _buf(64, offset=0, base=arena)
    right = _buf(64, offset=64, base=arena)
    src = _buf(128)

    deps = _deps([
        _call(Op.SINK, [_buf(128), full]),
        _call(Op.COPY, [left, src]),
        _call(Op.COPY, [right, src]),
    ])

    assert deps == [[], [0], [0]]
