"""Tests for sharing tables across rings."""

from math import prod

import numpy as np
import pytest

import ren
from ren.dtype import dtypes
from ren.engine.codegen import lower_calls
from ren.ir import Node
from ren.poly import Poly
from ren.ring import RingSpec
from ren import tables
from tests.utils import _ring, schedule_for


def _read_buf(table: Node) -> np.ndarray:
    return np.asarray(table.as_typed_buffer())


P0, P1, P2, P3, P4 = 17, 41, 73, 89, 97
N = 4


@pytest.mark.parametrize("dtype", [dtypes.uint32, dtypes.uint64])
@pytest.mark.parametrize("start", [0, 2])
def test_contiguous_table_views(dtype, start):
    # Use a fresh basis so the larger table is built first.
    ring = _ring(N, [19] * 5, dtype=dtype)
    child = tables.ring(ring[start : start + 3])
    full = tables.ring(ring)
    for attr in ("primes", "mont_radix32", "mont_r2", "n_inv", "mont_p_inv", "ntt_psis", "ntt_psis_inv"):
        root = getattr(full, attr)
        view = getattr(child, attr)
        assert view.dtype is dtype
        assert view.storage_base is root
        np.testing.assert_array_equal(_read_buf(view), _read_buf(root).reshape(5, -1)[start : start + 3].ravel())


def test_lower_calls_shares_ntt_tables_without_reordering_calls():
    ring = _ring(N, [23] * 5)
    small = ring[2:]
    x, y = (Poly.frombytes(bytes(r.nbytes), ring=r, device="c").realize() for r in (small, ring))
    first, second = lower_calls(schedule_for(x.ntt().node, y.ntt().node)).src

    view, root = tables.ring(small).ntt_psis, tables.ring(ring).ntt_psis
    assert view in first.inputs and root in second.inputs
    assert view.storage_base is root


def test_export_shares_tables_across_functions():
    ring = _ring(N, [29] * 5)
    child = ring[1:]
    small, large = (Poly.frombytes(bytes(r.nbytes), ring=r, device="python").realize() for r in (child, ring))
    ren.export({"small": (Poly.ntt, (small,)), "large": (Poly.ntt, (large,))}, name="ops")
    assert tables.ring(child).ntt_psis.storage_base is tables.ring(ring).ntt_psis


def test_forward_and_inverse_tables_share_independently():
    ring = RingSpec(N, (P0, P1, P2, P3, P4))
    full, child = tables.ring(ring), tables.ring(ring[1:])
    inverse = full.ntt_psis_inv
    assert child.ntt_psis_inv.storage_base is inverse
    assert child.ntt_psis.storage_base is not inverse.storage_base


def test_non_contiguous_independence():
    full = tables.ring(RingSpec(N, (P0, P1, P2, P3, P4))).primes
    subset = tables.ring(RingSpec(N, (P0, P2, P4))).primes
    assert subset.storage_base is not full
    np.testing.assert_array_equal(_read_buf(subset), [P0, P2, P4])


def test_rotation_factors_reuse_equivalent_offsets():
    ring = RingSpec(N, (P0, P1, P2, P3, P4))
    full, child = tables.ring(ring), tables.ring(ring[2:])
    root = full.rotation_factors(-1)
    view = child.rotation_factors(2 * N - 1)
    assert view is child.rotation_factors(-1)
    assert view.storage_base is root
    np.testing.assert_array_equal(_read_buf(view), _read_buf(root)[2 * N :])
    assert child.rotation_factors(1).storage_base is not root.storage_base


def test_views_do_not_cross_dtype():
    full = tables.ring(RingSpec(N, (P0, P1, P2, P3, P4), dtypes.uint64)).primes
    subset = tables.ring(RingSpec(N, (P0, P1, P2), dtypes.uint32)).primes
    assert subset.storage_base is not full
    assert subset.dtype is dtypes.uint32


def test_only_degree_independent_tables_share_across_degrees():
    small, large = (tables.ring(RingSpec(n, (P0, P4))) for n in (4, 8))
    assert small.mont_p_inv is large.mont_p_inv
    assert small.ntt_psis.size == 8
    assert large.ntt_psis.size == 16
    assert not np.array_equal(_read_buf(small.n_inv), _read_buf(large.n_inv))


def test_rescale_shares_rows_when_added_and_removed_primes_match():
    src = RingSpec(N, (P1, P2, P3, P4), dtypes.uint32)
    dst = RingSpec(N, (P1, P0, P3), dtypes.uint32)
    full, child = tables.rescale(src, dst), tables.rescale(src[1:], dst[1:])
    assert child.output_weights.storage_base is full.output_weights
    np.testing.assert_array_equal(_read_buf(child.output_weights), _read_buf(full.output_weights)[4:])
    np.testing.assert_array_equal(_read_buf(full.removed_indices), [1, 3])
    np.testing.assert_array_equal(_read_buf(full.dst_indices), [0, 0, 2])
    assert _read_buf(full.output_weights)[4] == 0
    # A different added product changes the scale even when the removed basis stays the same.
    quotient = tables.rescale(src[1:], dst[2:])
    assert quotient.output_weights.storage_base is not full.output_weights
    assert quotient.digit_weights is not full.digit_weights


@pytest.mark.parametrize("dtype,bits", [(dtypes.uint32, 31), (dtypes.uint64, 63)])
def test_rescale_tables_match_exact_values(dtype, bits):
    full = _ring(N, [bits] * 7, dtype=dtype)
    src, dst = full[:5], full[3:]
    removed = src.moduli[:3]
    prefixes = [prod(removed[:i]) for i in range(len(removed))]
    a, p = prod(dst.moduli[2:]), prod(removed)
    radix = 1 << (8 * dtype.itemsize)
    t = tables.rescale(src, dst)
    terms = [p // 2, *(-b for b in prefixes)]
    for i, q in enumerate(removed):
        inv = pow(prefixes[i], -1, q)
        row = _read_buf(t.digit_weights).reshape(len(removed), -1)[i]
        np.testing.assert_array_equal(row, [a * inv % q, *(term * radix * inv % q for term in terms)])
    for q, row in zip(dst.moduli, _read_buf(t.output_weights).reshape(len(dst.moduli), -1), strict=True):
        inv = pow(p, -1, q)
        np.testing.assert_array_equal(row, [a * inv * radix % q, *(v * inv * radix**2 % q for v in terms)])


def test_conversion_table_view_with_63_bit_parent():
    ring = _ring(8, [63, 61, 40])
    parent = tables.ring(ring).mont_radix32
    child = tables.ring(ring[1:]).mont_radix32
    actual = _read_buf(child)
    np.testing.assert_array_equal(actual, [(1 << 96) % q for q in ring.moduli[1:]])
    np.testing.assert_array_equal(actual, _read_buf(parent)[1:])
    assert child.storage_base is parent
