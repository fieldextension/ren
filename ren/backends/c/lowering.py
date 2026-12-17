from ren.backends.lowering import program, specialized
from ren.dtype import dtypes
from ren.engine.pattern import rules
from ren.ir import Node, Op
from ren.ring import RingSpec
from ren.tables import Tables

from .kernels import load_kernel


def _source(ring: RingSpec, filename: str) -> str:
    """Specialize a kernel file for the coefficient type and shape of `ring`."""
    tag = "u32" if ring.dtype is dtypes.uint32 else "u64"
    specialization = [
        f"typedef {ring.dtype.name} ren_coeff_t;",
        f"#define REN_N {ring.n}ULL",
        f"#define REN_NUM_PRIMES {len(ring.moduli)}ULL",
        *(f"#define ren_{op} ren_{op}_{tag}" for op in ("mont_mul", "mod_add", "mod_sub")),
    ]
    return "\n".join([load_kernel("modarith.h"), *specialization, load_kernel(filename)])


def _lower_ntt(kernel: Node, out: Node, node: Node) -> Node:
    ring = kernel.arg.ring
    rt = Tables(kernel.arg.device).ring(ring)
    source = _source(ring, "ntt.c")
    if node.op is Op.NTT:
        return Node.linear(program(source, "ren_ntt", (node.src[0], out, rt.primes, rt.mont_p_inv, rt.ntt_psis), outs=(1,)))
    return Node.linear(program(source, "ren_intt", (node.src[0], out, rt.primes, rt.mont_p_inv, rt.ntt_psis_inv, rt.n_inv), outs=(1,)))


call_lowering = rules([(specialized({Op.NTT, Op.INTT}), _lower_ntt)])
