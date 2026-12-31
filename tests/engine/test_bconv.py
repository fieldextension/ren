"""Exact RNS basis changes via a single generated kernel."""

from math import prod
from random import Random
from unittest.mock import patch

import pytest

from ren import jit
from ren.backends.c.compiler import CCompiler
from ren.backends.python import PythonRenderer
from ren.dtype import dtypes
from ren.engine.codegen import lower_calls, lower_kernel
from ren.engine.rules import rns
from ren.ir import AxisType, Node, Op
from ren.ir.call import kernel_params
from ren.poly import Poly
from ren.ring import Domain, Residue, RingSpec
from tests.utils import _ring, eval_scalar, schedule_for


def _encode(values, ring):
    radix = 1 << (8 * ring.dtype.itemsize)
    return b"".join((x * radix % q).to_bytes(ring.dtype.itemsize, "little") for q in ring.moduli for x in values)


def _expected(values, src, dst, mode):
    half = src.q // 2 if mode is Residue.BALANCED else 0
    reps = [(x + half) % src.q - half for x in values]
    return _encode(reps, dst)


def _unreduced(values, ring):
    radix = 1 << (8 * ring.dtype.itemsize)
    # Use the largest word congruent to x * radix modulo p to exercise unreduced inputs.
    return b"".join((radix - 1 - (radix - 1 - x * radix) % p).to_bytes(ring.dtype.itemsize, "little") for p in ring.moduli for x in values)


@pytest.mark.parametrize("dtype", [dtypes.uint32, dtypes.uint64])
@pytest.mark.parametrize("mode", list(Residue))
@pytest.mark.parametrize(
    "device",
    [
        "python",
        pytest.param("c", marks=pytest.mark.skipif(not CCompiler().is_available(), reason="requires a C compiler")),
        pytest.param("cuda:0", marks=pytest.mark.requires_cuda),
    ],
)
def test_bconv_exact_boundary_and_replay(dtype, mode, device):
    src = RingSpec(8, (17, 97), dtype)
    dst = RingSpec(8, (113, 97, 17), dtype)
    values = [0, 1, 823, 824, 825, 826, 1647, 1648]
    source = Poly(values, src, device=device).realize()
    expected = _expected(values, src, dst, mode)

    def lift(x: Poly) -> Poly:
        return x.lift_to_ring(dst, residue=mode)

    result = lift(source)
    assert result.tobytes() == expected
    assert result.ring == dst and result.domain is Domain.COEFF

    exported = lift(source)
    body, bindings = exported.export()
    linear = Poly.compile(body)
    (call,) = linear.src
    assert call.body.arg.outs == (0,)
    assert call.body.arg.threads == (1 if device == "c" else src.n)
    Poly.run(linear, bindings)
    assert exported.tobytes() == expected

    replay = jit(lift)
    assert replay(source).tobytes() == expected
    changed = [-1, -2, -824, -825, 0, 824, 825, 1649]
    assert replay(Poly(changed, src, device=device).realize()).tobytes() == _expected(changed, src, dst, mode)


def test_bconv_shares_loads_and_writes_disjoint_planes():
    src = RingSpec(8, (17, 97))
    dst = RingSpec(8, (113, 97, 17))
    x = Poly(list(range(src.n)), src, device="python").realize()
    linear = schedule_for(x.lift_to_ring(dst).node)
    (call,) = lower_calls(linear).src
    assert call.inputs == linear.src[0].inputs
    body = call.body
    nodes = tuple(body.toposort())
    out, source = kernel_params(nodes)
    assert (out.arg.slot, out.size, source.arg.slot, source.size) == (0, dst.storage_size, 1, src.storage_size)
    idx = Node.range(src.n, 0, AxisType.WEAK)
    assert {n for n in nodes if n.op is Op.LOAD} == {source.index(idx + i * src.n).load() for i in range(2)}
    assert [store.src[0] for store in body.stores] == [out.index(idx + j * src.n) for j in range(3)]
    assert not {n.op for n in nodes} & {Op.TO_RING, Op.TO_RNS, Op.FROM_RNS, Op.BUFFER}
    lowered = lower_kernel(body, PythonRenderer())
    assert all(n.dtype is not dtypes.uint128 and n.op is not Op.RANGE for n in lowered.toposort())


@pytest.mark.parametrize("dtype", [dtypes.uint32, dtypes.uint64])
@pytest.mark.parametrize("mode", list(Residue))
def test_bconv_preserves_unreduced_shared_words(dtype, mode):
    src = RingSpec(8, (17, 97), dtype)
    values = [0, -1, 1, 824, 825, -825, 1648, 1649]
    raw = _unreduced(values, src)
    x = Poly.frombytes(raw, ring=src)
    dst = RingSpec(src.n, (97, 113), dtype)
    assert x._to_ring(dst, residue=mode).tobytes() == raw[src.n * dtype.itemsize :] + _expected(values, src, dst[1:], mode)


@pytest.mark.parametrize("dtype", [dtypes.uint32, dtypes.uint64])
def test_bconv_single_digit_and_same_shape_specialization(dtype):
    dst = RingSpec(8, (17,), dtype)
    for moduli in [(113,), (113, 97), (113, 193)]:
        src = RingSpec(8, moduli, dtype)
        values = [0, 16, 17, 112, 113, src.q // 2, src.q // 2 + 1, -1]
        x = Poly(values, src).realize()
        for mode in Residue:
            assert x._to_ring(dst, residue=mode).tobytes() == _expected(values, src, dst, mode)


@pytest.mark.parametrize("device", ["python", pytest.param("cuda:0", marks=pytest.mark.requires_cuda)])
def test_bconv_ntt_segment_lift_and_consumer(device):
    dst = RingSpec(8, (113, 17, 97, 193), dtypes.uint32)
    src = dst[1:3]
    values = [0, 1, 412, 413, 824, 825, -1, -2]
    x = Poly(values, dst, device=device).realize()
    view = x.to_quotient_ring(src).realize()
    assert view.lift_to_ring(dst).tobytes() == _expected(values, src, dst, Residue.BALANCED)
    segment = x.ntt().realize().to_quotient_ring(src).realize()
    lifted = (segment + segment).lift_to_ring(dst)
    result = (lifted.ntt() * 3).realize()
    assert result.ring == dst and result.domain is Domain.NTT
    expected = [3 * ((2 * v + src.q // 2) % src.q - src.q // 2) for v in values]
    assert result.intt().tobytes() == _expected(expected, dst, dst, Residue.BALANCED)


@pytest.mark.parametrize(
    "src,q",
    [
        (RingSpec(8, (113,), dtypes.uint32), 17),
        (RingSpec(8, (17, 97), dtypes.uint32), 113),
        # The bound including the last digit is exactly q * 2**32.
        (RingSpec(8, (1494760049, 1944489473, 2131570321, 2105439569, 627088897), dtypes.uint32), 17),
        *((ring[:20], ring.moduli[-1]) for ring in (_ring(8, [31] * 21, dtype=dtypes.uint32), _ring(8, [63] * 21))),
    ],
    ids=["one-digit", "one-group", "exact-limit", "many-u32", "many-u64"],
)
def test_bconv_weighted_sum_delays_reduction_until_the_bound(src, q):
    radix = 1 << (8 * src.dtype.itemsize)
    prefixes = [prod(src.moduli[:i]) for i in range(len(src.moduli))]
    bounds = [(p - 1) * (w * radix**2 % q) for p, w in zip(src.moduli, prefixes)]
    rng = Random(7)
    columns = [[0, p - 1, p // 2, 1, *(rng.randrange(p) for _ in range(4))] for p in src.moduli]
    values = [sum(d * w for d, w in zip(digits, prefixes)) for digits in zip(*columns)]

    with patch.object(rns, "mont_reduce", wraps=rns.mont_reduce) as reduce:
        actual = eval_scalar(lambda *digits: rns._weighted_sum(list(digits), src, q), columns, src.dtype)
    assert actual == [v * radix % q for v in values]
    # Each REDC must consume the longest safe consecutive group, including the last partial group.
    if len(src.moduli) <= 2:
        assert reduce.call_count == 1
    else:
        assert reduce.call_count > 1
    start = 0
    for call in reduce.call_args_list:
        slots = sorted(n.arg.slot for n in call.args[0].toposort() if n.op is Op.PARAM)
        assert slots
        end = start + len(slots)
        assert slots == list(range(start + 1, end + 1))
        assert sum(bounds[start:end]) < q * radix
        if end < len(bounds):
            assert sum(bounds[start : end + 1]) >= q * radix
        start = end
    assert start == len(bounds)


@pytest.mark.parametrize("dtype", [dtypes.uint32, dtypes.uint64])
def test_rescale_reuses_one_kernel_across_bases_and_limb_positions(dtype):
    full = _ring(8, [30] * 8, dtype=dtype)
    calls = []
    for src, dst in [(full[:5], full[3:6]), (full[3:], full[2:5])]:
        x = Poly(list(range(src.n)), src, device="python").realize()
        linear = schedule_for(x.rescale(dst.moduli).node)
        (call,) = lower_calls(linear).src
        assert call.inputs[:2] == linear.src[0].inputs
        assert call.inputs[2:] and all(arg.storage_base.op is Op.TABLE for arg in call.inputs[2:])
        assert not {n.op for n in call.body.toposort()} & {Op.RESCALE, Op.TABLE, Op.CONST_ARRAY}
        calls.append(call)
    assert calls[0].body is calls[1].body
    assert calls[0].inputs[2:] != calls[1].inputs[2:]


@pytest.mark.parametrize("dtype,bits", [(dtypes.uint32, 31), (dtypes.uint64, 63)])
@pytest.mark.parametrize(
    "size,indices",
    [(5, (3, 1)), (5, (6, 3, 0, 2, 1)), (5, (6, 3, 7, 1, 5)), (14, (14, 7, 1))],
    ids=["quotient", "single-mixed", "mixed", "many-removed"],
)
def test_rescale_unreduced_words_and_replay(dtype, bits, size, indices):
    full = _ring(8, [bits] * 15, dtype=dtype)
    src = full[:size]
    dst = RingSpec(8, tuple(full.moduli[i] for i in indices), dtype)
    removed = prod(p for p in src.moduli if p not in dst.moduli)
    added = prod(q for q in dst.moduli if q not in src.moduli)
    # Solve x * added = r (mod removed) for the two remainders closest to removed / 2.
    lo, hi = (r * pow(added, -1, removed) % removed for r in (removed // 2, removed // 2 + 1))
    values = [0, 1, lo, hi, -lo, -hi, src.q // 2, src.q - 1]
    rescale = jit(lambda x: x.rescale(dst.moduli))
    for coeffs in (values, values[::-1]):
        source = Poly.frombytes(_unreduced(coeffs, src), ring=src).realize()
        rounded = [(x * dst.q + src.q // 2) // src.q for x in coeffs]
        assert rescale(source).tobytes() == _encode(rounded, dst)
