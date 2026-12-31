import operator
from collections.abc import Sequence
from functools import cache
from typing import Any

import numpy as np

from ren.ir.node import python_alu
import ren.montgomery as mont
from ren.allocator import HostAllocator
from ren.backend import Backend
from ren.dtype import DType, dtypes, to_np_dtype
from ren.engine.codegen import linearize
from ren.engine.pattern import pat, rules
from ren.ir import AxisType, Node, Op
from ren.backends.python.random import rand
from ren.ring import RingSpec
from ren import tables


# Batch at most 64K coefficients, or one row for larger degrees.
_NTT_BATCH_COEFFS = 1 << 16


_handlers = rules([
    (pat.n(python_alu), lambda n: (n.src, lambda k, src, fn=python_alu[n.op]: fn(*src))),
    (pat.n(Op.WHERE), lambda n: (n.src, lambda k, src: np.where(*src))),
    # Only the value passes through; the other sources order it and may have no value.
    (pat.n(Op.AFTER), lambda n: (n.src[:1], lambda k, src: src[0])),
    # A register holds one value per element, each either shared by all work items or an array over them.
    (pat.n(Op.BUFFER), lambda n: ((), lambda k, src: [None] * n.arg.size)),
    (pat.n(Op.RANGE), lambda n: (n.src, lambda k, src: int(src[0]))),
    (pat.n(Op.END), lambda n: ((), lambda k, src: None)),
    (pat.n(Op.SPECIAL, arg=(AxisType.WEAK, 0)), lambda n: (n.src, lambda k, src: np.arange(int(src[0]), dtype=to_np_dtype(dtypes.index)))),
    (pat.n(Op.CAST, pat(Op.CONST)), lambda n: ((), lambda k, src, value=np.asarray(n.const_val, dtype=to_np_dtype(n.dtype)): value)),
    (pat.n(Op.CAST), lambda n: (n.src, lambda k, src: src[0])),
    (pat.n(Op.CONST_ARRAY), lambda n: ((), lambda k, src, value=np.asarray(n.arg, dtype=to_np_dtype(n.dtype)): value)),
    (pat.n(Op.CONST), lambda n: ((), lambda k, src: n.arg)),
    (pat.n(Op.INDEX), lambda n: (n.src, lambda k, src: (src[0], src[1]))),
    (pat.n(Op.LOAD), lambda n: (n.src, lambda k, src: operator.getitem(*src[0]))),
    (pat.n(Op.STORE, (pat(Op.INDEX), pat())), lambda n: (n.src, lambda k, src: operator.setitem(*src[0], src[1]))),
    (pat.n(Op.STORE, (pat(Op.PARAM), pat())), lambda n: (n.src, lambda k, src: operator.setitem(src[0], slice(None), src[1]))),
    (pat.n(Op.BITREVERSE), lambda n: (n.src, lambda k, src: _bit_reverse(src[0], n.arg))),
    (pat.n(Op.NTT), lambda n: (n.src, lambda k, src: k.backend._handle_ntt(k.ring, src[0]))),
    (pat.n(Op.INTT), lambda n: (n.src, lambda k, src: k.backend._handle_intt(k.ring, src[0]))),
    (pat.n(Op.RANDOM), lambda n: (n.src, lambda k, src: rand(n.arg, k.ring, key=src[0].tobytes(), stream_id=src[1]))),
])


def _cast(val: Any, dtype: DType) -> np.ndarray:
    dt_np = to_np_dtype(dtype)
    if isinstance(val, np.ndarray) and val.dtype == dt_np:
        return val
    return np.asarray(val, dtype=dt_np)


class PythonProgram:
    def __init__(self, backend: PythonBackend, body: Node):
        self.params = body.arg.params
        (kernel,) = body.src
        self.backend, self.ring = backend, kernel.arg.ring
        self.program = []
        needed = {kernel}
        for node in reversed(linearize(kernel)):
            if node not in needed or node.op is Op.PARAM:
                continue
            if node.op is Op.SINK:
                needed.update(node.src)
                continue
            if (prepared := _handlers.match(node)) is None:
                raise NotImplementedError(f"python backend: unsupported op {node.op}")
            src, handler = prepared
            # AFTER and END also keep the effects they order; those have no value to release.
            deps = node.src if node.op in {Op.AFTER, Op.END} else src
            # The first consumer found backwards is the last use during execution.
            release = () if node.op is Op.END else tuple(s for s in dict.fromkeys(deps) if s not in needed and s.op not in {Op.STORE, Op.END})
            needed.update(deps)
            self.program.append((node, src, handler, release))
        self.program.reverse()
        self._plan_loops()

    def _plan_loops(self) -> None:
        """Locate each loop and keep values that a loop reads from outside alive until it exits."""
        self.loops: dict[int, tuple[int, tuple[Node, ...]]] = {}  # RANGE position -> (END position, values to release on exit)
        self.starts: dict[int, int] = {}  # END position -> RANGE position
        if not any(node.op is Op.RANGE for node, *_ in self.program):
            return
        open_loops: list[int] = []
        inside: list[tuple[int, ...]] = []  # Loops that repeat each program position.
        defined: dict[Node, tuple[int, ...]] = {}
        for position, (node, *_) in enumerate(self.program):
            if node.op is Op.END:
                self.starts[position] = open_loops.pop()
            inside.append(tuple(open_loops))
            if node.op is Op.RANGE:
                # The loop variable is assigned inside; the bound is read once on entry.
                open_loops.append(position)
            defined[node] = tuple(open_loops)
        on_exit: dict[int, list[Node]] = {start: [] for start in self.starts.values()}
        for position, (node, src, handler, release) in enumerate(self.program):
            repeats = inside[position]
            kept = []
            for source in release:
                outer = defined.get(source, ())  # Parameters are bound before the program.
                if len(repeats) > len(outer):
                    # Release after the outermost loop that repeats this use but not the definition.
                    on_exit[repeats[len(outer)]].append(source)
                else:
                    kept.append(source)
            self.program[position] = (node, src, handler, tuple(kept))
        self.loops = {start: (end, tuple(on_exit[start])) for end, start in self.starts.items()}

    def __call__(self, args: Sequence[Any]) -> None:
        values: dict[Node, Any] = {
            p: arg if p.is_scalar_param else np.frombuffer(arg, dtype=to_np_dtype(p.dtype), count=p.arg.size)
            for p, arg in zip(self.params, args, strict=True)
        }
        program, loops, starts = self.program, self.loops, self.starts
        iterations: dict[int, tuple[int, int]] = {}  # RANGE position -> (next value, bound)
        position = 0
        while position < len(program):
            node, operands, handler, release = program[position]
            if node.op is Op.END:
                position = starts[position]
                continue
            if node.op is Op.RANGE:
                if (state := iterations.get(position)) is None:
                    state = (0, handler(self, [values[s] for s in operands]))
                value, bound = state
                if value >= bound:
                    iterations.pop(position, None)
                    end, exited = loops[position]
                    for source in (*release, *exited):
                        del values[source]
                    position = end + 1
                    continue
                iterations[position] = (value + 1, bound)
                values[node] = _cast(value, node.dtype)
                position += 1
                continue
            value = handler(self, [values[s] for s in operands])
            if node.op is not Op.STORE:
                # An address or a register passes through as it is.
                untyped = node.op is Op.INDEX or node.dtype is dtypes.weakint or type(value) is list
                values[node] = value if untyped else _cast(value, node.dtype)
            for source in release:
                del values[source]
            position += 1


class PythonRenderer:
    call_lowering = None
    compiler = None
    supported_special_axes = frozenset({AxisType.WEAK})
    supported_dtypes = frozenset({dtypes.bool, dtypes.index, dtypes.uint32, dtypes.uint64})

    def render(self, nodes: tuple[Node, ...]) -> None:
        return None


renderer = PythonRenderer()


class PythonBackend(Backend):
    device = "python"

    def __init__(self) -> None:
        self._allocator = HostAllocator()

    @property
    def allocator(self) -> HostAllocator:
        return self._allocator

    def synchronize(self) -> None:
        return None

    def finalize(self) -> None:
        return None

    @cache
    def runtime(self, body: Node) -> PythonProgram:
        return PythonProgram(self, body)

    def _rns_rows(self, data: Any, ring: RingSpec) -> np.ndarray:
        return np.asarray(data, dtype=to_np_dtype(ring.dtype)).reshape(len(ring.moduli), ring.n)

    def _handle_ntt(self, ring: RingSpec, operand: Any) -> np.ndarray:
        rt = tables.ring(ring)
        rows = self._rns_rows(operand, ring).copy()
        primes = np.asarray(ring.moduli, dtype=np.uint64)
        p_inv = np.asarray(rt.mont_p_inv.as_typed_buffer(), dtype=np.uint64)
        psis = self._rns_rows(rt.ntt_psis.as_typed_buffer(), ring)
        batch_size = max(1, _NTT_BATCH_COEFFS // ring.n)
        for start in range(0, len(primes), batch_size):
            batch = slice(start, start + batch_size)
            rows[batch] %= primes[batch, None]
            _ntt_forward(primes[batch], p_inv[batch], psis[batch], rows[batch])
        return rows.reshape(-1)

    def _handle_intt(self, ring: RingSpec, operand: Any) -> np.ndarray:
        rt = tables.ring(ring)
        rows = self._rns_rows(operand, ring).copy()
        primes = np.asarray(ring.moduli, dtype=np.uint64)
        p_inv = np.asarray(rt.mont_p_inv.as_typed_buffer(), dtype=np.uint64)
        psis_inv = self._rns_rows(rt.ntt_psis_inv.as_typed_buffer(), ring)
        n_inv = np.asarray(rt.n_inv.as_typed_buffer(), dtype=np.uint64)
        batch_size = max(1, _NTT_BATCH_COEFFS // ring.n)
        for start in range(0, len(primes), batch_size):
            batch = slice(start, start + batch_size)
            rows[batch] %= primes[batch, None]
            _ntt_backward(primes[batch], p_inv[batch], psis_inv[batch], n_inv[batch], rows[batch])
        return rows.reshape(-1)


def _bit_reverse(x: np.ndarray, bits: int) -> np.ndarray | np.integer:
    r = np.zeros_like(x)
    for _ in range(bits):
        r = (r << 1) | (x & 1)
        x = x >> 1
    return r


def _ntt_forward(primes: np.ndarray, p_inv: np.ndarray, psis: np.ndarray, coeffs: np.ndarray) -> None:
    batch_size, n = coeffs.shape
    word_bits = coeffs.dtype.itemsize * 8
    q, q_inv = primes[:, None, None], p_inv[:, None, None]
    t = n
    m = 1
    while m < n:
        t //= 2
        blocks = coeffs.reshape(batch_size, m, 2, t)
        u = blocks[:, :, 0, :].astype(np.uint64)
        v = mont.mul(
            blocks[:, :, 1, :].astype(np.uint64, copy=False),
            psis[:, m : 2 * m, None].astype(np.uint64, copy=False),
            q,
            q_inv,
            word_bits,
        )
        blocks[:, :, 0, :] = mont.add(u, v, q)
        blocks[:, :, 1, :] = mont.sub(u, v, q)
        m *= 2


def _ntt_backward(primes: np.ndarray, p_inv: np.ndarray, psis_inv: np.ndarray, n_inv_mont: np.ndarray, coeffs: np.ndarray) -> None:
    batch_size, n = coeffs.shape
    word_bits = coeffs.dtype.itemsize * 8
    q, q_inv = primes[:, None, None], p_inv[:, None, None]
    t = 1
    m = n
    while m > 1:
        h = m // 2
        blocks = coeffs.reshape(batch_size, h, 2, t)
        top = blocks[:, :, 0, :].astype(np.uint64, copy=False)
        bottom = blocks[:, :, 1, :].astype(np.uint64, copy=False)
        summed = mont.add(top, bottom, q)
        diff = mont.sub(top, bottom, q)
        blocks[:, :, 0, :] = summed
        blocks[:, :, 1, :] = mont.mul(diff, psis_inv[:, h : 2 * h, None].astype(np.uint64, copy=False), q, q_inv, word_bits)
        t *= 2
        m //= 2
    coeffs[:] = mont.mul(coeffs.astype(np.uint64, copy=False), n_inv_mont[:, None], primes[:, None], p_inv[:, None], word_bits)
