from collections.abc import Sequence
from functools import partial

from ren.buffer import Buffer
from ren.dtype import dtypes
from ren.engine.pattern import Pat, RuleSet, pat, rules
from ren.ir import Node, Op
from ren.ir.node import KernelInfo, ProgramInfo, from_rns_limb_count
from ren.ring import Residue
from ren.tables import Tables

from .kernels import load_kernel
from .ntt import _build_merge_ntt_schedule, _build_radix8_ntt_schedule


_RESIDUE_MODE = {
    Residue.NONNEGATIVE: "RenResidueMode::Nonnegative",
    Residue.BALANCED: "RenResidueMode::Balanced",
}


def _tpl(name: str, *args: str) -> str:
    return f"{name}<{', '.join(args)}>"


def _u64(value: int) -> Node:
    return Node.const(value, dtypes.uint64)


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


def _lower_to_ring(kernel: Node, out: Node, node: Node) -> Node:
    tables = Tables(kernel.arg.device)
    src_ring, dst_ring = kernel.arg.ring, node.arg.ring
    src = node.src[0]
    n = src_ring.n
    num_src, num_dst = len(src_ring.moduli), len(dst_ring.moduli)
    name_args = src_ring.dtype.name, f"{num_src}ULL", f"{num_dst}ULL", _RESIDUE_MODE[node.arg.residue]

    bc = tables.base_change(src_ring, dst_ring)
    dst_rt = tables.ring(dst_ring)
    if num_dst > num_src and dst_ring.moduli[:num_src] == src_ring.moduli:
        # Prefix extension keeps the existing limbs and synthesizes the new
        # ones with Montgomery tables.
        name = _tpl("ren_rns_prefix_extend", *name_args)
        args = (src, out, _u64(n), dst_rt.primes, dst_rt.mont_p_inv, bc.inv_src, bc.mi_r2_scaled, bc.prod_r2_scaled)
        return _linear(program("rns_ops.cu", name, args, outs=(1,), threads=n * num_dst))

    # General base change may mix copied limbs and lifted limbs, so the
    # kernel receives both the shared-prime index map and the full CRT
    # tables for the remaining destinations.
    src_rt = tables.ring(src_ring)
    name = _tpl("ren_base_change_coeff", *name_args)
    mont = (src_rt.primes, dst_rt.primes, src_rt.mont_p_inv, dst_rt.mont_p_inv)
    args = (src, out, _u64(n), *mont, bc.dst_src_indices, bc.inv_src, bc.mi_r2_scaled, bc.prod_r2_scaled)
    return _linear(program("base_change.cu", name, args, outs=(1,), threads=n))


def _lower_to_rns(kernel: Node, out: Node, node: Node) -> Node:
    ring = kernel.arg.ring
    rt = Tables(kernel.arg.device).ring(ring)
    n, num_primes = ring.n, len(ring.moduli)
    name = _tpl("ren_to_rns_limbs", ring.dtype.name, f"{node.arg.limb_count}U")
    args = (node.src[0], out, _u64(n), _u64(num_primes), rt.primes, rt.mont_p_inv, rt.mont_r2, rt.mont_radix32)
    return _linear(program("rns_ops.cu", name, args, outs=(1,), threads=n * num_primes))


def _lower_from_rns(kernel: Node, out: Node, node: Node) -> Node:
    ring = kernel.arg.ring
    rt = Tables(kernel.arg.device).ring(ring)
    name = _tpl("ren_from_rns_limbs", ring.dtype.name, f"{len(ring.moduli)}U", f"{from_rns_limb_count(ring)}U")
    # src holds RNS Montgomery limbs, dst receives signed u32 limbs, one thread per coefficient.
    mont = (rt.primes, rt.mont_p_inv, rt.mont_r2, rt.mont_radix32)
    crt = (rt.crt_inverses, rt.crt_partial_prods, rt.crt_q, rt.crt_q_half)
    args = (node.src[0], out, _u64(ring.n), *mont, *crt)
    return _linear(program("rns_ops.cu", name, args, outs=(1,), threads=ring.n))


def _lower_rescale(kernel: Node, out: Node, node: Node) -> Node:
    tables = Tables(kernel.arg.device)
    src_ring, dst_ring = kernel.arg.ring, node.arg
    src_rt, dst_rt = tables.ring(src_ring), tables.ring(dst_ring)
    rescale = tables.rescale(src_ring, dst_ring)
    mont = (src_rt.primes, dst_rt.primes, src_rt.mont_p_inv, dst_rt.mont_p_inv)
    indices = (rescale.removed_src_indices, rescale.dst_src_indices)
    factors = (rescale.inv_src, rescale.mi_r2_scaled, rescale.prod_r2_scaled, rescale.inv_prod_mont)
    args: tuple[Node | Buffer, ...] = (node.src[0], out, _u64(src_ring.n), *mont, *indices, *factors)
    if dst_ring.is_quotient_of(src_ring):
        name = "ren_rescale_quotient"
    else:
        name = "ren_rescale_mixed"
        args += (rescale.added_prod_removed_mont, rescale.added_prod_dst_mont)
    name = _tpl(name, src_ring.dtype.name, f"{rescale.removed_src_indices.size}ULL", f"{len(dst_ring.moduli)}ULL")
    return _linear(program("rescale.cu", name, args, outs=(1,), threads=src_ring.n))


def _specialized(op: Op | set[Op]) -> Pat:
    """Bind the output parameter for both direct and indexed stores."""
    return pat.kernel.sink(pat.out(Op.PARAM).unwrap(Op.INDEX).store(pat.node(op)))


_base_rules = rules([
    (_specialized(Op.RESCALE), _lower_rescale),
    (_specialized(Op.TO_RING), _lower_to_ring),
    (_specialized(Op.TO_RNS), _lower_to_rns),
    (_specialized(Op.FROM_RNS), _lower_from_rns),
])


def call_lowering(arch: str) -> RuleSet:
    ntt = _specialized({Op.NTT, Op.INTT})
    return _base_rules + rules([(ntt, partial(_lower_ntt, arch=arch))])
