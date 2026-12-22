import bisect
import ctypes
import itertools
from collections import defaultdict, deque
from collections.abc import Hashable, Iterable, Iterator
from dataclasses import dataclass
from fractions import Fraction
from functools import cache, cached_property
from math import prod
from typing import ClassVar

import mpmath
import numpy as np

import ren.montgomery as mont
from ren.dtype import DType, dtypes, from_np_dtype, to_np_dtype
from ren.ir import Node
from ren.ir.node import from_rns_limb_count
from ren.prof import trace
from ren.ring import RingSpec
from ren.utils import find_contiguous_subset


def _table(data: np.ndarray) -> Node:
    return Node.table(from_np_dtype(data.dtype), data.tobytes())


def _readonly_array(arr: np.ndarray) -> np.ndarray:
    arr.setflags(write=False)
    return arr


@cache
def _get_bitrev_indices(n: int) -> np.ndarray:
    """Get bit-reversal permutation indices for size n (cached)."""
    bits = n.bit_length() - 1
    indices = np.arange(n, dtype=np.int64)
    rev = np.zeros_like(indices)
    for b in range(bits):
        rev |= ((indices >> b) & 1) << (bits - 1 - b)
    return _readonly_array(rev)


@dataclass(frozen=True)
class NTTParams:
    """NTT parameters shared by rings with the same degree and prime."""

    n: int
    p: int
    root: int

    @cached_property
    def psis(self) -> np.ndarray:
        psis = np.empty(self.n, dtype=np.uint64)
        psi_power = 1
        for i in range(self.n):
            psis[i] = psi_power
            psi_power = (psi_power * self.root) % self.p
        return _readonly_array(psis)


@cache
def _ntt_params(n: int, q: int) -> NTTParams:
    if n <= 0 or (n & (n - 1)) != 0:
        raise ValueError(f"NTT parameters require n to be a power of two, got n={n}")
    if q <= 1 or (q - 1) % (2 * n) != 0:
        raise ValueError(f"NTT parameters require q > 1 and (q-1) divisible by 2n, got n={n}, q={q}")

    group_order = q - 1
    exponent = group_order // (2 * n)
    psi = 0
    for t in range(2, q):
        candidate = pow(t, exponent, q)
        if pow(candidate, n, q) != 1:
            psi = candidate
            break
    return NTTParams(n=n, p=q, root=psi)


def _pack_u32_bignums(values: tuple[int, ...], limb_count: int) -> np.ndarray:
    """Pack ints as [len(values), limb_count] little-endian u32 bignums."""
    out = np.zeros((len(values), limb_count), dtype=np.uint32)
    for i, v in enumerate(values):
        for w in range(limb_count):
            out[i, w] = (v >> (32 * w)) & 0xFFFFFFFF
    return _readonly_array(out)


@cache
def crt_precompute(moduli: tuple[int, ...]) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Precompute partial products and modular inverses for CRT.

    Returns (partial_prods, inverses) where:
    - partial_prods[i] = product of moduli[0:i]
    - inverses[i] = partial_prods[i]^(-1) mod moduli[i]
    """
    k = len(moduli)
    partial_prods = [1] * k
    inverses = [1] * k

    prod = 1
    for i in range(1, k):
        prod *= moduli[i - 1]
        partial_prods[i] = prod
        inverses[i] = pow(prod % moduli[i], -1, moduli[i])

    return tuple(partial_prods), tuple(inverses)


type _Row = int | tuple[int, ...] | np.ndarray


@dataclass(frozen=True)
class RingTables:
    """Immutable tables for a ring, computed on first use."""

    ring: RingSpec

    _tables: ClassVar[defaultdict[tuple[DType, int, Hashable], dict[tuple[int, ...], Node]]] = defaultdict(dict)

    @property
    def primes(self) -> Node:
        return self._rows("primes", self.ring.moduli)

    @property
    def mont_p_inv(self) -> Node:
        return self._rows("p_inv", (ctx.p_inv for ctx in self._contexts()))

    @property
    def mont_r2(self) -> Node:
        # R^2 mod p, for using Montgomery multiplication to convert to Montgomery form.
        # Shoup multiplication may be faster but requires twice as much storage.
        return self.r2_scaled((1,))

    @property
    def mont_radix32(self) -> Node:
        # Base 2^32 in Montgomery form, for signed integer limb conversion.
        return self.encoded_scalar(1 << 32)

    @property
    def n_inv(self) -> Node:
        return self.encoded_inverse(self.ring.n)

    @property
    def ntt_psis(self) -> Node:
        return self._psi_table(1, 0)

    @property
    def ntt_psis_inv(self) -> Node:
        return self._psi_table(-1, 0)

    @cached_property
    def cofactors(self) -> tuple[int, ...]:
        return tuple(self.ring.q // p for p in self.ring.moduli)

    @cached_property
    def cofactor_inverses(self) -> Node:
        values = [pow(m, -1, p) for m, p in zip(self.cofactors, self.ring.moduli, strict=True)]
        return _table(np.array(values, dtype=to_np_dtype(self.ring.dtype)))

    @cached_property
    def crt_inverses(self) -> Node:
        # partial_prods[i]^{-1} mod moduli[i], normal form, one scalar per prime.
        _, inverses = crt_precompute(self.ring.moduli)
        vals = np.array(inverses, dtype=to_np_dtype(self.ring.dtype))
        return _table(vals)

    @cached_property
    def crt_partial_prods(self) -> Node:
        # partial_prods[i] = prod(moduli[:i]) as [k, limb_count] little-endian u32.
        partial_prods, _ = crt_precompute(self.ring.moduli)
        out = _pack_u32_bignums(partial_prods, from_rns_limb_count(self.ring))
        return _table(out)

    @cached_property
    def crt_q(self) -> Node:
        out = _pack_u32_bignums((self.ring.q,), from_rns_limb_count(self.ring))
        return _table(out)

    @cached_property
    def crt_q_half(self) -> Node:
        out = _pack_u32_bignums((self.ring.q // 2,), from_rns_limb_count(self.ring))
        return _table(out)

    def encoded_scalar(self, value: int) -> Node:
        return self._rows(("scalar", value), (ctx.encode(value) for ctx in self._contexts()))

    def encoded_inverse(self, value: int) -> Node:
        rows = (ctx.encode(pow(value, -1, ctx.modulus)) for ctx in self._contexts())
        return self._rows(("inverse", value), rows)

    def r2_scaled(self, values: tuple[int, ...]) -> Node:
        """One row per prime with one R²-scaled entry per value."""
        rows = (tuple(v * ctx.r2 % ctx.modulus for v in values) for ctx in self._contexts())
        return self._rows(("r2", values), rows, width=len(values))

    def rotation_factors(self, k: int) -> Node:
        # A shift by k multiplies each NTT value by the kth power of its odd root.
        k %= 2 * self.ring.n
        return self._psi_table(2 * k, k)

    def _psi_table(self, step: int, offset: int) -> Node:
        n = self.ring.n

        def rows() -> Iterator[np.ndarray]:
            exponents = step * _get_bitrev_indices(n) + offset
            # psi**n == -1, so each wrap around the cached powers flips the sign.
            wraps, indices = np.divmod(exponents, n)
            negate = wraps & 1
            for ctx in self._contexts():
                p = ctx.modulus
                powers = _ntt_params(n, p).psis[indices]
                yield ctx.encode(np.where(negate, p - powers, powers))

        return self._rows(("psi", step, offset), rows(), width=n)

    def _contexts(self) -> Iterator[mont.Montgomery]:
        return (mont.context(self.ring.dtype, p) for p in self.ring.moduli)

    def _rows(self, key: Hashable, rows: Iterable[_Row], *, width: int = 1) -> Node:
        """Reuse contiguous rows before consuming the generator, one scalar or vector per prime."""
        moduli, dtype = self.ring.moduli, self.ring.dtype
        tables = self._tables[dtype, width, key]
        if moduli in tables:
            return tables[moduli]
        for primes, root in tables.items():
            if (offset := find_contiguous_subset(primes, moduli)) is not None:
                table = root.view(len(moduli) * width, offset * width)
                break
        else:
            with trace("tables.rows"):
                row_dtype = np.dtype((to_np_dtype(dtype), (width,)))
                table = _table(np.fromiter(rows, dtype=row_dtype, count=len(moduli)))
        tables[moduli] = table
        return table


@dataclass(frozen=True)
class BaseChangeTables:
    """Precomputed tables for RNS base conversion."""

    src: RingSpec
    dst: RingSpec

    def __post_init__(self) -> None:
        if self.src.n != self.dst.n:
            raise ValueError(f"ring degree mismatch: {self.src.n} != {self.dst.n}")
        if self.src.dtype is not self.dst.dtype:
            raise ValueError(f"ring dtype mismatch: {self.src.dtype} != {self.dst.dtype}")

    @property
    def inv_src(self) -> Node:
        return ring(self.src).cofactor_inverses

    @property
    def mi_r2_scaled(self) -> Node:
        return ring(self.dst).r2_scaled(ring(self.src).cofactors)

    @property
    def prod_r2_scaled(self) -> Node:
        return ring(self.dst).r2_scaled((self.src.q,))


class RescaleTables:
    """Precomputed constants and limb positions for one rescale."""

    def __init__(self, src: RingSpec, dst: RingSpec):
        positions = {p: i for i, p in enumerate(src.moduli)}
        dst_primes = set(dst.moduli)
        removed = tuple(p for p in src.moduli if p not in dst_primes)
        self.dst = dst
        self.removed = RingSpec(src.n, removed, src.dtype)
        self.removed_src_indices = tuple(positions[p] for p in removed)
        self.dst_src_indices = tuple(positions.get(p) for p in dst.moduli)
        self.added_prod = prod(p for p in dst.moduli if p not in positions)
        self.base_change = base_change(self.removed, dst)

    @cached_property
    def index_tables(self) -> tuple[Node, Node]:
        removed = np.array(self.removed_src_indices, dtype=np.uint32)
        # Rescale kernels use UINT32_MAX for primes that only occur in the destination.
        dst = np.array([i if i is not None else 0xFFFFFFFF for i in self.dst_src_indices], dtype=np.uint32)
        return _table(removed), _table(dst)

    @property
    def added_prod_removed_mont(self) -> Node:
        return ring(self.removed).encoded_scalar(self.added_prod)

    @property
    def added_prod_dst_mont(self) -> Node:
        return ring(self.dst).encoded_scalar(self.added_prod)

    @property
    def inv_prod_mont(self) -> Node:
        return ring(self.dst).encoded_inverse(self.removed.q)


def _tree_node_type(dtype: DType) -> type[ctypes.Structure]:
    ctype = {dtypes.int8: ctypes.c_int8, dtypes.int16: ctypes.c_int16, dtypes.int32: ctypes.c_int32}.get(dtype)
    if ctype is None:
        raise ValueError(f"unsupported dtype {dtype}")

    class TreeNode(ctypes.Structure):
        _fields_ = [("split_point", ctypes.c_uint32), ("children", ctype * 3)]

    return TreeNode


class TreeNodeEncoder:
    def __init__(self, sample_dtype: DType):
        self.struct = _tree_node_type(sample_dtype)
        self.node_size = ctypes.sizeof(self.struct)
        self.sample_dtype = sample_dtype

    def pack_node(self, split_point: int, children: tuple[int, int, int]):
        if __debug__:
            cutoff = 1 << (8 * self.sample_dtype.itemsize - 1)
            for child in children:
                assert child < cutoff and ~child < cutoff
        return bytearray(self.struct(split_point=split_point, children=children))

    def unpack_node(self, bytes: memoryview, index: int) -> ctypes.Structure:
        offset = index * self.node_size
        return self.struct.from_buffer_copy(bytes[offset : offset + self.node_size])


class DiscreteGaussianTables:
    """Sampling tree and combination weights for a discrete Gaussian, built on first use.

    Each node of the Knuth-Yao tree contains a 32-bit value.  The generator will
    consume 32 uniform random bits and check whether these bits are less than,
    equal to, or greater than this value.  It will then either produce an
    output or move on to another node.  If the two values were equal,
    then the generator will use 32 new bits of randomness in the next
    comparison.  If the two values were not equal, it will use the same 32 bits
    of randomness again.

    It is assumed that the distribution produces values in some interval [0,n].
    """

    SAMPLING_SECURITY = 140
    # add some extra precision to account for rounding errors and the fact
    # that we may be combining multiple samples
    _SAMPLING_SECURITY_EXTRA_PRECISION = SAMPLING_SECURITY + 7
    MAX_DEPTH = (_SAMPLING_SECURITY_EXTRA_PRECISION + 31) // 32
    MPMATH_PRECISION = MAX_DEPTH * 32
    _mp = mpmath.mp.clone()
    _mp.prec = MPMATH_PRECISION
    # Discrete gaussian large with large standard deviation is implemented
    # using the algorithm described in https://eprint.iacr.org/2017/259.pdf.
    # Note that we write formulas in terms of standard deviations, while
    # the most instances of "s" in the paper are sqrt(2*pi) times the standard
    # deviation.  The reciprocal of "\eta" is also sqrt(2*pi) times a certain
    # standard deviation.
    _DISCRETE_GAUSSIAN_MAX_TABLE_SIZE = 1 << 13
    # By Lemma 2.2, the probability of choosing a value at least x stdevs from
    # 0 is at most 2 e^(-x^2 / 2) * (1 + epsilon) / (1 - epsilon),
    # where epsilon is very small.  (Here, we have accounted for the factor of
    # sqrt(2 * pi) mentioned above.)
    # We cut off when this quantity becomes smaller than
    # 2^(-_SAMPLING_SECURITY_EXTRA_PRECISION).
    _DISCRETE_GAUSSIAN_CUTOFF_NUM_STDEVS = _mp.sqrt(_mp.mpf(_SAMPLING_SECURITY_EXTRA_PRECISION + 1) * 2 * _mp.log(2))
    # _DISCRETE_GAUSSIAN_SMALL_STDEV_INV is chosen so that a discrete gaussian
    # with standard deviation 1 / _DISCRETE_GAUSSIAN_SMALL_STDEV_INV has
    # probability at least 1 / ( 1 + epsilon ) of being 1,
    # where epsilon = 2**(-_SAMPLING_SECURITY_EXTRA_PRECISION).
    # Equivalently, it is at least sqrt(2 * pi) times the quantity denoted
    # \eta_{\epsilon}(Z) in the paper.  See the bottom of p.5.
    _DISCRETE_GAUSSIAN_SMALL_STDEV_INV = _mp.sqrt(2 * _mp.log(2 + (1 << (_SAMPLING_SECURITY_EXTRA_PRECISION + 1))))
    # A factor used to estimate the value z_i appearing in equations (4)
    # and (5) in the paper in terms of s_i.  From these equations, we find
    # that z_i^2 is approximately s_i / (2 * eta).
    # We substitute stdev * sqrt(2 * pi) for s_i and
    # _DISCRETE_GAUSSIAN_SMALL_STDEV_INV / sqrt(2 * pi) for eta.
    # We find that z_i^2 is about stdev * pi / (_DISCRETE_GAUSSIAN_SMALL_STDEV_INV).
    _MULTI_DISCRETE_GAUSSIAN_Z_ESTIMATE_FACTOR = _mp.pi / (_DISCRETE_GAUSSIAN_SMALL_STDEV_INV)
    # The factor appearing in equation (4) in the paper.
    # We need to choose z_i at most
    # s_{i-1} / (sqrt(2) * eta)
    # = stdev_{i-1} * pi * sqrt(2) / _DISCRETE_GAUSSIAN_SMALL_STDEV_INV
    # = stdev_{i-1} * sqrt(2) * _MULTI_DISCRETE_GAUSSIAN_ESTIMATE_FACTOR
    _MULTI_DISCRETE_GAUSSIAN_Z_BOUND_FACTOR = _MULTI_DISCRETE_GAUSSIAN_Z_ESTIMATE_FACTOR * _mp.sqrt(2)
    del _DISCRETE_GAUSSIAN_SMALL_STDEV_INV

    def __init__(self, stdev: Fraction):
        # If the standard deviation is large, we use Lemma 5.1 of
        # https://eprint.iacr.org/2017/259.pdf to repeatedly approximate a
        # discrete gaussian distribution by a linear combination of two
        # discrete gaussian distributions with smaller standard deviation,
        # until the standard deviation is small enough to use Knuth-Yao sampling.
        #
        # Unlike Algorithm 2 in the paper, we do not have a fixed small
        # standard deviation.  Instead, we choose the small standard deviation
        # by working backwards from `stdev`, choosing the largest allowed value
        # of the linear combination parameter z at each step.
        base_stdev = self._mp.mpmathify(stdev)
        z_values = []
        while (size := self._cdf_len(base_stdev)) > self._DISCRETE_GAUSSIAN_MAX_TABLE_SIZE:
            z, base_stdev = self._large_discrete_gaussian_z(base_stdev)
            z_values.append(z)
        self._base_stdev = base_stdev
        self._base_size = size
        self._z_values = tuple(z_values)

    @cached_property
    def max_coefficient(self) -> int:
        """Upper bound on the magnitude of a sampled coefficient."""
        # Each combination z*x + (z-1)*y multiplies the magnitude bound by 2*z-1.
        return (self._base_size - 1) * prod(2 * z - 1 for z in self._z_values)

    @property
    def base_sample_dtype(self) -> DType:
        if self._base_size <= 1 << 7:
            return dtypes.int8
        elif self._base_size <= 1 << 15:
            return dtypes.int16
        elif self._base_size <= 1 << 31:
            return dtypes.int32
        else:
            raise ValueError("Table is too large")

    @cached_property
    def encoder(self) -> TreeNodeEncoder:
        return TreeNodeEncoder(self.base_sample_dtype)

    @cached_property
    def base_sampler_table(self) -> Node:
        return Node.table(dtypes.uint32, bytes(self._generate_tree()))

    @cached_property
    def sample_combination_table(self) -> Node | None:
        return _table(np.array(self._z_values, dtype=np.uint64)) if self._z_values else None

    @classmethod
    def _large_discrete_gaussian_z(cls, stdev: mpmath.MpfType) -> tuple[int, mpmath.MpfType]:
        # We implement the algorithm SampleI from the paper.  We work backward
        # to find the value of s_0 that will make s_i = stdev * sqrt(2 * pi).
        # Find z, new_stdev so that a discrete gaussian with standard deviation
        # stdev can be approximated by z times a discrete gaussian with
        # standard deviation new_stdev plus z - 1 times another discrete
        # gaussian with standard deviation new_stdev.
        # See Lemma 5.1.
        z_estimate = int(cls._mp.sqrt(stdev * cls._MULTI_DISCRETE_GAUSSIAN_Z_ESTIMATE_FACTOR))
        # z_estimate is guaranteed to work; z_estimate + 1 may or may not work
        for z in range(z_estimate + 1, max(z_estimate, 1) - 1, -1):
            new_stdev = stdev / cls._mp.sqrt(z * z + (z - 1) * (z - 1))
            if z <= cls._MULTI_DISCRETE_GAUSSIAN_Z_BOUND_FACTOR * new_stdev:
                return (z, new_stdev)
        raise AssertionError("Failed to find a valid z")

    @classmethod
    def _cdf_len(cls, stdev: mpmath.MpfType) -> int:
        return int(cls._mp.ceil(cls._DISCRETE_GAUSSIAN_CUTOFF_NUM_STDEVS * stdev))

    def _cdf(self) -> list[mpmath.MpfType]:
        factor = 1 / (2 * self._base_stdev * self._base_stdev)
        # Zero gets half the weight because the sampler chooses the sign separately.
        weights = (self._mp.mpf("0.5") if n == 0 else self._mp.exp(-n * n * factor) for n in range(self._base_size))
        cumulative = list(itertools.accumulate(weights))
        total = cumulative[-1]
        return [value / total for value in cumulative]

    def _generate_tree(self) -> bytearray:
        precision = 32 * self.MAX_DEPTH
        total = 1 << precision
        cuts = [int(p * total) for p in self._cdf()]
        end = bisect.bisect_left(cuts, total)
        if not end:
            return self.encoder.pack_node(0, (0, 0, 0))

        queue = deque([(0, end, precision - 32)])
        tree = bytearray()

        def child(start: int, end: int, shift: int) -> int:
            if start == end:
                return start
            queue.append((start, end, shift))
            return ~len(queue)

        while queue:
            start, end, shift = queue.popleft()
            low = cuts[start - 1] if start else 0
            midpoint = (low + cuts[end]) // 2
            pivot = bisect.bisect_left(cuts, midpoint, start, end)
            if pivot == end or (pivot > start and midpoint - cuts[pivot - 1] < cuts[pivot] - midpoint):
                pivot -= 1
            prefix = cuts[pivot] >> shift

            # All cuts with this prefix need the next word to distinguish their outcomes.
            first = bisect.bisect_left(cuts, prefix << shift, start, end)
            after = bisect.bisect_left(cuts, (prefix + 1) << shift, first, end)
            left = child(start, first, shift)
            equal = child(first, after, shift - 32) if shift else after
            right = child(after, end, shift)
            tree += self.encoder.pack_node(prefix & 0xFFFFFFFF, (left, equal, right))
        return tree


ring = cache(RingTables)
base_change = cache(BaseChangeTables)
rescale = cache(RescaleTables)
discrete_gaussian = cache(DiscreteGaussianTables)
