"""Check CUDA program lowering without a GPU."""

from unittest.mock import Mock

import pytest

from ren import prof
from ren.context import Context
from ren.backends.cuda import lowering
from ren.backends.cuda.renderer import CUDARenderer
from ren.device import Device
from ren.dtype import dtypes
from ren.engine.codegen import to_program
from ren.engine.realize import compile_linear
from ren.engine.schedule import schedule
from ren.ir import Node, Op
from ren.ir.node import KernelInfo, ParamArg
from ren.ir.call import kernel_params
from ren.ring import Domain, RingSpec
from ren.tables import Tables
from ren.poly import Poly
from tests.utils import _ring, render_cuda

N = 16
RING = _ring(N, [31, 31, 31, 31])


@pytest.fixture
def python_tables(monkeypatch):
    """Use Python buffers for the tables that lowering looks up on cuda:0."""
    monkeypatch.setitem(Tables._instances, "cuda:0", Tables("python"))
    backend = Mock(call_lowering=lowering.call_lowering("sm_120"), renderer=CUDARenderer())
    monkeypatch.setitem(Device._backends, "cuda:0", backend)


def _param(slot: int, dtype, size: int) -> Node:
    return Node(Op.PARAM, dtype, arg=ParamArg(slot, size, "cuda:0"))


def _specialized(op: Op, ring: RingSpec, *, arg=None, out_dtype=None, out_size=None, in_dtype=None, in_size=None) -> Node:
    """Build the scheduler's SINK(STORE(out, op(in))) for a specialized operation."""
    source = _param(1, in_dtype or ring.dtype, in_size or ring.storage_size)
    out_dtype = out_dtype or ring.dtype
    value = Node(op, out_dtype, (source,), arg)
    return Node(Op.SINK, src=(_param(0, out_dtype, out_size or ring.storage_size).store(value),), arg=KernelInfo("cuda:0", ring))


def _generated() -> Node:
    ring = RING[:2]
    idx = Node(Op.GIDX, dtypes.index)
    out, a, b = (_param(i, ring.dtype, ring.storage_size) for i in range(3))
    value = (a.index(idx).load() + b.index(idx).load()).mod_reduce(None)
    return Node(Op.SINK, src=(out.index(idx).store(value),), arg=KernelInfo("cuda:0", ring, Domain.NTT))


def test_generated_program():
    body = _generated()
    program = to_program(body, CUDARenderer())
    sink, source = program.src
    assert (program.op, sink.op, source.op) == (Op.PROGRAM, Op.SINK, Op.SOURCE)
    assert tuple(p.arg.slot for p in program.arg.params) == (0, 1, 2) and program.arg.outs == (0,)
    assert program.arg.threads == body.arg.ring.storage_size
    assert f"void {sink.arg.name}(" in source.arg


def test_ntt_rotation_and_multiplication_share_cuda_source():
    ring = _ring(4, [31])
    x, y = (Poly(values, ring).ntt().realize() for values in ([1, 2, 3, 4], [4, 3, 2, 1]))
    linear, _ = schedule(Node.sink(x.rotate(1).node, (x * y).node))
    rotate, mul = linear.src
    assert render_cuda(rotate.body) == render_cuda(mul.body)


def _lower(body: Node) -> tuple[Node, ...]:
    """Return the CUDA calls for this scheduled kernel."""
    call = body.call(*kernel_params(body.toposort()))
    return compile_linear(Node(Op.LINEAR, src=(call,))).src


@pytest.mark.parametrize("body", [_generated(), _specialized(Op.NTT, RING[:2])], ids=["generated", "ntt"])
def test_profile_uses_kernel_entry_point(body, monkeypatch, python_tables):
    events = []
    monkeypatch.setattr(prof, "cpu_events", events)
    with Context(PROFILE=1):
        (call,) = _lower(body)
    assert [event.name for event in events if event.name.startswith("make_kernel:")] == [f"make_kernel:{call.body.src[0].arg.name}"]
