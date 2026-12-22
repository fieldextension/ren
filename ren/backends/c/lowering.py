from ren.backends.lowering import program, specialized
from ren.dtype import dtypes
from ren.engine.pattern import rules
from ren.ir import Node, Op
from ren.polydist import SparseTernary, Ternary, UniformBounded, UniformModQ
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


def _u64(value: int) -> Node:
    return Node.const(value, dtypes.uint64)


def _validate_chacha_blocks(blocks: int) -> None:
    if blocks > 1 << 32:
        raise ValueError("Random operation exceeds the ChaCha20 block counter")


def _lower_random(kernel: Node, out: Node, node: Node) -> Node:
    ring = kernel.arg.ring
    key, stream_id = node.src
    rt = tables.ring(ring)
    n, num_primes = ring.n, len(ring.moduli)
    # random.c defines every sampler. Give them the same prefix so we emit the file once per ring shape.
    prefix = kernel.arg.name.removesuffix("_random")
    suffix = f"u{ring.dtype.itemsize * 8}_{n}_{num_primes}"
    functions = ("ternary", "sparse_ternary", "uniform_bounded", "uniform_mod_q", "encode")
    names = {f"ren_random_{f}": f"{prefix}_random_{f}_{suffix}" for f in functions}
    source = "\n".join([load_kernel("random.h"), _source(ring, "random.c", names)])

    def launch(sampler: str, *args: Node) -> Node:
        return Node.linear(program(source, names[f"ren_random_{sampler}"], (out, key, *args), outs=(0,)))

    if isinstance(node.arg, UniformModQ):
        _validate_chacha_blocks(n * num_primes)
        return launch("uniform_mod_q", rt.primes, stream_id)

    montgomery = (rt.primes, rt.mont_p_inv, rt.mont_r2)
    match node.arg:
        case SparseTernary(h=h):
            _validate_chacha_blocks((h + 15) // 16)
            return launch("sparse_ternary", *montgomery, stream_id, _u64(h))
        case Ternary():
            _validate_chacha_blocks(n)
            return launch("ternary", *montgomery, stream_id)
        case UniformBounded(bound=bound):
            if bound >= 1 << 63:
                raise ValueError("C uniform bound must be less than 2^63")
            _validate_chacha_blocks(n)
            return launch("uniform_bounded", *montgomery, stream_id, _u64(bound))
        case _:
            raise NotImplementedError(f"Unsupported distribution: {node.arg}")


call_lowering = rules([
    (specialized({Op.NTT, Op.INTT}), _lower_ntt),
    (specialized(Op.RANDOM), _lower_random),
])
