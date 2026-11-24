from collections.abc import Sequence
from functools import partial

from ren.buffer import Buffer
from ren.dtype import dtypes
from ren.engine.pattern import Pat, RuleSet, pat, rules
from ren.ir import Node, Op
from ren.ir.node import KernelInfo, ProgramInfo
from ren.tables import Tables

from .kernels import load_kernel
from .ntt import _build_merge_ntt_schedule, _build_radix8_ntt_schedule


def _i32(value: int) -> Node:
    return Node.const(value, dtypes.int32)


def program(
    filename: str,
    name: str,
    args: Sequence[Node | Buffer],
    *,
    outs: tuple[int, ...],
    threads: int = 0,
    global_size: tuple[int, ...] = (),
    local_size: tuple[int, ...] = (),
    shared_mem: int = 0,
) -> Node:
    """Bind each argument of a handwritten CUDA launch to a CALL slot."""
    inputs = tuple(Node.from_buffer(arg) if isinstance(arg, Buffer) else arg for arg in args)
    params = tuple(Node.param(i, arg) for i, arg in enumerate(inputs))
    sink = Node.sink(*params).replace(arg=KernelInfo(inputs[outs[0]].device, name=name))
    info = ProgramInfo(params, outs, threads, global_size, local_size, shared_mem)
    return Node(Op.PROGRAM, src=(sink, Node(Op.SOURCE, arg=load_kernel(filename))), arg=info).call(*inputs)


def _linear(*calls: Node) -> Node:
    """Return the kernel launches in execution order."""
    return Node(Op.LINEAR, src=calls)


def _lower_ntt(kernel: Node, out: Node, node: Node, *, arch: str) -> Node:
    """Read the input in the first NTT phase and run later phases in place on the output."""
    tables = Tables(kernel.arg.device)
    ring = kernel.arg.ring
    src = node.src[0]
    rt = tables.ring(ring)
    inverse = node.op is Op.INTT
    # Measured on RTX PRO 6000 with 256-thread uint32 / 128-thread uint64 row tiles.
    use_radix8 = arch == "sm_120" and ring.n == 65536 and (ring.dtype is dtypes.uint32 or len(ring.moduli) >= 5)
    schedule = _build_radix8_ntt_schedule if use_radix8 else _build_merge_ntt_schedule
    n_power = _i32(ring.n.bit_length() - 1)
    ring_tables = (rt.ntt_psis_inv, rt.primes, rt.mont_p_inv, rt.n_inv) if inverse else (rt.ntt_psis, rt.primes, rt.mont_p_inv)
    calls = []
    for phase in schedule(ring, inverse=inverse):
        args = (src, out, *ring_tables, n_power, _i32(phase.logm), _i32(phase.outer_count))
        grid = (*phase.grid_xy, len(ring.moduli))
        call = program("ntt.cu", phase.kernel_name, args, outs=(1,), global_size=grid, local_size=phase.block, shared_mem=phase.shared_bytes)
        calls.append(call)
        src = out
    return _linear(*calls)


def _specialized(op: Op | set[Op]) -> Pat:
    """Bind the output parameter for both direct and indexed stores."""
    return pat.kernel.sink(pat.out(Op.PARAM).unwrap(Op.INDEX).store(pat.node(op)))


def call_lowering(arch: str) -> RuleSet:
    ntt = _specialized({Op.NTT, Op.INTT})
    return rules([(ntt, partial(_lower_ntt, arch=arch))])
