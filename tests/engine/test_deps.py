from ren.dtype import dtypes
from ren.engine.deps import compute_deps
from ren.ir import Node, Op


def _buf(size: int) -> Node:
    return Node.alloc("python", size, dtypes.uint8)


def _call(op: Op, args: list[Node], writes: tuple[int, ...] = (0,)) -> Node:
    body = Node.sink(*(Node.param(i, args[i]).store(Node.const(0, args[i].dtype)) for i in writes)) if op is Op.SINK else Node(op)
    return Node(Op.CALL, src=(body, *args))


def test_compute_deps_tracks_every_output():
    x, a, b, y = [_buf(8) for _ in range(4)]
    calls = [
        _call(Op.SINK, [a, x, b], (0, 2)),
        _call(Op.SINK, [y, b]),
        _call(Op.SINK, [a, a, y]),
    ]

    assert compute_deps(calls) == [[], [0], [0, 1]]


def test_compute_deps_ignores_disjoint_views_of_same_arena():
    arena = _buf(256)
    left = arena.view(64, 0)
    right = arena.view(64, 128)
    src = _buf(64)

    deps = compute_deps([
        _call(Op.COPY, [left, src]),
        _call(Op.SINK, [right, src]),
    ])

    assert deps == [[], []]


def test_compute_deps_tracks_overlapping_views_of_same_arena():
    arena = _buf(256)
    written = arena.view(96, 32)
    read = arena.view(96, 64)
    src = _buf(96)

    deps = compute_deps([
        _call(Op.COPY, [written, src]),
        _call(Op.SINK, [read, src]),
    ])

    assert deps == [[], [0]]


def test_compute_deps_keeps_unoverwritten_read_ranges():
    arena = _buf(256)
    full = arena.view(128, 0)
    left = arena.view(64, 0)
    right = arena.view(64, 64)
    src = _buf(128)

    deps = compute_deps([
        _call(Op.SINK, [_buf(128), full]),
        _call(Op.COPY, [left, src]),
        _call(Op.COPY, [right, src]),
    ])

    assert deps == [[], [0], [0]]


def test_nested_views_use_byte_offsets():
    arena = _buf(32)
    words = arena.view(4, 8, dtypes.uint32)
    calls = [
        _call(Op.COPY, [arena.view(8, 16), _buf(8)]),
        _call(Op.COPY, [_buf(8), words.view(8, 0, dtypes.uint8)]),
        _call(Op.COPY, [_buf(8), words.view(8, 2, dtypes.uint8)]),
    ]
    assert compute_deps(calls) == [[], [], [0]]
