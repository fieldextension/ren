from ren.backends.lowering import program, specialized
from ren.dtype import dtypes
from ren.engine.pattern import rules
from ren.ir import Node, Op
from ren.ring import RingSpec
from ren import tables

from .kernels import load_kernel


def _source(ring: RingSpec, filename: str, names: dict[str, str]) -> str:
    """Specialize a kernel file for the coefficient type and shape of `ring`."""
    tag = "u32" if ring.dtype is dtypes.uint32 else "u64"
    defines = {
        "ren_coeff_t": ring.dtype.name,
        "REN_N": f"{ring.n}ULL",
        "REN_NUM_PRIMES": f"{len(ring.moduli)}ULL",
        **{f"ren_{op}": f"ren_{op}_{tag}" for op in ("mont_mul", "mod_add", "mod_sub")},
        **names,
    }
    return "\n".join([
        load_kernel("modarith.h"),
        *(f"#define {k} {v}" for k, v in defines.items()),
        load_kernel(filename),
        *(f"#undef {k}" for k in defines),
    ])


def _lower_ntt(kernel: Node, out: Node, node: Node) -> Node:
    ring = kernel.arg.ring
    rt = tables.ring(ring)
    # ntt.c defines both transforms. Give them the same prefix so we emit the file once per ring shape.
    prefix = kernel.arg.name.removesuffix(f"_{node.op.name.lower()}")
    suffix = f"u{ring.dtype.itemsize * 8}_{ring.n}_{len(ring.moduli)}"
    names = {f"ren_{op}": f"{prefix}_{op}_{suffix}" for op in ("ntt", "intt")}
    source = _source(ring, "ntt.c", names)
    if node.op is Op.NTT:
        return Node.linear(program(source, names["ren_ntt"], (node.src[0], out, rt.primes, rt.mont_p_inv, rt.ntt_psis), outs=(1,)))
    return Node.linear(program(source, names["ren_intt"], (node.src[0], out, rt.primes, rt.mont_p_inv, rt.ntt_psis_inv, rt.n_inv), outs=(1,)))


call_lowering = rules([(specialized({Op.NTT, Op.INTT}), _lower_ntt)])
