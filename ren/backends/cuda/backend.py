import ctypes
import os
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction
from functools import cache, cached_property
from typing import Any, ClassVar

from ren.backend import Backend
from ren.buffer import Buffer
from ren.context import DEBUG
from ren.dtype import DType, dtypes
from ren.engine.pattern import Pat, RuleSet, pat, rules
from ren.ir import Op
from ren.ir.node import Node
from ren.polydist import DiscreteGaussian, SparseTernary, Ternary, UniformBounded, UniformModQ
from ren.random import ChaChaRng
from ren.ring import RingSpec
from ren.tables import Tables

from . import api as cuda, lowering
from .allocator import CUDAAllocator
from .compiler import CUDACompiler
from .graph import CUDAQueueGraphRunner
from .kernels import get_headers, load_kernel
from .queue import ComputeQueue, CopyQueue, Signal
from .renderer import CUDARenderer


_SCALAR_CTYPES: dict[DType, type[ctypes._SimpleCData]] = {dtypes.int32: ctypes.c_int, dtypes.uint64: ctypes.c_ulonglong}


def _validate_chacha_blocks(blocks: int) -> None:
    if blocks > 1 << 32:
        raise ValueError("Random operation exceeds the ChaCha20 block counter")


@dataclass
class CUDAKernelSpec:
    """A compiled CUDA function and its launch configuration."""

    func: Any
    grid: tuple[int, ...]
    block: tuple[int, ...]
    shared_mem: int
    fixed_args: list[Any]
    arg_indices: tuple[int, ...]

    def args(self, values: Sequence[Any]) -> list[Any]:
        return [values[i] for i in self.arg_indices] + self.fixed_args


@dataclass
class CUDAKernelProgram:
    specs: list[CUDAKernelSpec]
    backend: CUDABackend
    argtypes: tuple[type[ctypes._SimpleCData], ...]

    def args(self, values: Sequence[int]) -> list[Any]:
        """Build fresh argument cells in program parameter order."""
        return [ctype(int(value)) for ctype, value in zip(self.argtypes, values, strict=True)]

    def __call__(self, values: Sequence[int]) -> None:
        cuda.ctx_set_current(self.backend.context)
        inputs = self.args(values)
        for spec in self.specs:
            args = spec.args(inputs)
            self.backend.compute_queue.launch(spec.func, spec.grid, spec.block, args, spec.shared_mem)


def _specialized(op: Op | set[Op]) -> Pat:
    return pat.program(Op.PROGRAM, (pat().sink(pat().store(pat.node(op))),))


def _launch_indices(program: Node, node: Node) -> tuple[int, int]:
    """Locate the input and output in the program signature, which can skip CALL slots."""
    slots = tuple(p.arg.slot for p in program.arg.params)
    return slots.index(node.src[0].arg.slot), slots.index(program.arg.outs[0])


class CUDABackend(Backend):
    renderer = CUDARenderer()
    arch: str
    device: str
    graph = CUDAQueueGraphRunner
    _all_backends: ClassVar[list[CUDABackend]] = []

    def __init__(self, device: str):
        device_id = int(device.split(":")[1]) if ":" in device else 0
        self.device = device

        cuda.init(0)

        self.device_id = device_id
        self.cu_device = cuda.device_get(device_id)
        self.arch = cuda.get_arch(device_id)
        self.compiler = CUDACompiler(self.arch, headers=get_headers())
        self.context = cuda.ctx_create(self.cu_device)

        cuda.ctx_set_current(self.context)

        # Enable peer access against already-open CUDA backends so inter-device
        # copies can use direct device pointers when the hardware supports it.
        for other in CUDABackend._all_backends:
            if cuda.device_can_access_peer(self.device_id, other.device_id):
                cuda.ctx_set_current(other.context)
                cuda.ctx_enable_peer_access(self.context)
                cuda.ctx_set_current(self.context)
                cuda.ctx_enable_peer_access(other.context)
                if DEBUG >= 2:
                    print(f"P2P enabled: {device} <-> {other.device}")

        CUDABackend._all_backends.append(self)

        # Keep compute and copy on separate queues and use one signal per queue
        # for cross-queue waits. That preserves overlap without introducing a
        # full graph dependency tracker here.
        self.compute_queue = ComputeQueue()
        self.copy_queue = CopyQueue()
        self._copy_signal = Signal()
        self._compute_signal = Signal()

        self.sm_count = cuda.device_get_sm_count(device_id)
        self._allocator = CUDAAllocator(self)
        self.call_lowering = lowering.call_lowering(self.arch)
        self.tables = Tables(device)
        self._block_size_cache: dict[tuple, int] = {}
        self._make_kernel_cache: dict[Node, CUDAKernelProgram] = {}
        # We can't allocate buffers in the constructor, so set default rng lazily
        self._default_rng: ChaChaRng | None = None
        if DEBUG >= 1:
            print(f"cuda backend init device={device} arch={self.arch}")

    @property
    def allocator(self) -> CUDAAllocator:
        return self._allocator

    def set_default_rng(self, rng: ChaChaRng):
        if not isinstance(rng, ChaChaRng):
            raise TypeError("rng must be a ChaChaRng")
        if rng.device != self.device:
            raise ValueError(f"RNG device mismatch: {rng.device} != {self.device}")
        self._default_rng = rng

    def default_rng(self) -> ChaChaRng:
        if self._default_rng is None:
            self.set_default_rng(ChaChaRng(self.device, os.urandom(ChaChaRng.seed_size)))
        assert self._default_rng is not None
        return self._default_rng

    def _launch_dims(self, func: Any, size: int, shared_mem: int = 0) -> tuple[tuple[int], tuple[int]]:
        block_hint = self._get_optimal_block_size(func, shared_mem)
        grid_hint = (size + block_hint - 1) // block_hint
        waves = (grid_hint + self.sm_count - 1) // self.sm_count
        # decrease the block size to try to launch full waves
        denom = 32 * waves * self.sm_count
        warps_per_block = (size + denom - 1) // denom
        block_hint_2 = 32 * warps_per_block
        # stalls tend to increase below 4 warps / sm
        block = max(min(block_hint, 128), block_hint_2)
        grid = (size + block - 1) // block
        return (grid,), (block,)

    def _get_optimal_block_size(self, func: Any, shared_mem_bytes: int = 0) -> int:
        cache_key = (id(func), shared_mem_bytes)
        if cache_key in self._block_size_cache:
            return self._block_size_cache[cache_key]

        _, block = cuda.occupancy_max_potential_block_size(func, shared_mem_bytes)
        self._block_size_cache[cache_key] = block
        if DEBUG >= 2:
            print(f"occupancy: block={block} smem={shared_mem_bytes}")
        return block

    def synchronize(self) -> None:
        cuda.ctx_set_current(self.context)
        self.compute_queue.synchronize()
        self.copy_queue.synchronize()

    def finalize(self) -> None:
        try:
            cuda.ctx_set_current(self.context)
            self.synchronize()
            self.allocator.free_cache()
            self.allocator.free_staging()
            # Close queue-owned handles before releasing the device's primary
            # context reference.
            self._copy_signal.close()
            self._compute_signal.close()
            self.compute_queue.close()
            self.copy_queue.close()
            cuda.primary_ctx_release(self.cu_device)
        except Exception:
            pass
        if self in CUDABackend._all_backends:
            CUDABackend._all_backends.remove(self)

    def make_kernel(self, body: Node) -> CUDAKernelProgram:
        if (program := self._make_kernel_cache.get(body)) is None:
            cuda.ctx_set_current(self.context)
            if (specs := self._launch_handlers.match(body)) is None:
                raise ValueError(f"Unsupported CUDA program: {body.op}")
            argtypes = tuple(_SCALAR_CTYPES[p.dtype] if p.is_scalar_param else ctypes.c_void_p for p in body.arg.params)
            program = self._make_kernel_cache[body] = CUDAKernelProgram(specs, self, argtypes)
        return program

    def _compile_file(self, filename: str, name: str) -> Any:
        return self._compile(load_kernel(filename), name)

    @cache
    def _compile(self, source: str, name: str) -> Any:
        cubin, lowered_name = self.compiler.compile(source, f"&{name}")
        # A module belongs to the context it is loaded into.
        cuda.ctx_set_current(self.context)
        func = cuda.module_get_function(cuda.module_load_data(cubin), lowered_name)

        if DEBUG >= 1:
            print(f"compiled kernel: name={name} lowered={lowered_name.decode()}")
        if DEBUG >= 2:
            print(source)

        return func

    @cached_property
    def _launch_handlers(self) -> RuleSet:
        return rules([
            (_specialized(Op.RANDOM), self._build_random_launch),
            (pat.program(Op.PROGRAM, (pat(Op.SINK), pat(Op.SOURCE))), self._build_source_launch),
        ])

    def _build_source_launch(self, program: Node) -> list[CUDAKernelSpec]:
        sink, source = program.src
        info = program.arg
        func = self._compile(source.arg, sink.arg.name)
        grid, block = self._launch_dims(func, info.threads, info.shared_mem) if info.threads else (info.global_size, info.local_size)
        return [CUDAKernelSpec(func, grid, block, info.shared_mem, fixed_args=[], arg_indices=tuple(range(len(info.params))))]

    def _build_random_launch(self, program: Node, *, node: Node) -> list[CUDAKernelSpec]:
        key_slot, out_slot = _launch_indices(program, node)
        ring = program.src[0].arg.ring
        dist = node.arg.dist
        stream_id = int(node.arg.stream_id)
        match dist:
            case DiscreteGaussian(n=_, stdev=stdev):
                return self._build_random_discrete_gaussian_launch(ring, out_slot, key_slot, stream_id, stdev)
            case SparseTernary():
                return self._build_random_sparse_ternary_launch(ring, out_slot, key_slot, stream_id, dist)
            case Ternary():
                return self._build_random_ternary_launch(ring, out_slot, key_slot, stream_id)
            case UniformBounded(n=_, bound=bound):
                return self._build_random_uniform_bounded_launch(ring, out_slot, key_slot, stream_id, bound)
            case UniformModQ():
                return self._build_random_uniform_mod_q_launch(ring, out_slot, key_slot, stream_id)
            case _:
                raise NotImplementedError(f"Unsupported distribution: {dist}")

    def _build_random_sparse_ternary_launch(
        self,
        ring: RingSpec,
        out_slot: int,
        key_slot: int,
        stream_id: int,
        dist: SparseTernary,
    ) -> list[CUDAKernelSpec]:
        func = self._compile_file("rand.cu", f"ren_random_sparse_ternary<{ring.dtype.name}>")
        rt = self.tables.ring(ring)
        _validate_chacha_blocks((dist.h + 15) // 16)
        num_threads = 256
        args = [
            ctypes.c_void_p(int(rt.primes._buf)),
            ctypes.c_void_p(int(rt.mont_p_inv._buf)),
            ctypes.c_void_p(int(rt.mont_r2._buf)),
            ctypes.c_ulonglong(stream_id),
            ctypes.c_ulonglong(ring.n),
            ctypes.c_ulonglong(len(ring.moduli)),
            ctypes.c_ulonglong(dist.h),
        ]
        return [CUDAKernelSpec(func=func, grid=(1,), block=(num_threads,), shared_mem=0, fixed_args=args, arg_indices=(out_slot, key_slot))]

    def _build_random_ternary_launch(self, ring: RingSpec, out_slot: int, key_slot: int, stream_id: int) -> list[CUDAKernelSpec]:
        func = self._compile_file("rand.cu", f"ren_random_ternary<{ring.dtype.name}>")
        rt = self.tables.ring(ring)
        _validate_chacha_blocks(ring.n)
        num_threads = ring.n
        args = [
            ctypes.c_void_p(int(rt.primes._buf)),
            ctypes.c_void_p(int(rt.mont_p_inv._buf)),
            ctypes.c_void_p(int(rt.mont_r2._buf)),
            ctypes.c_ulonglong(stream_id),
            ctypes.c_ulonglong(ring.n),
            ctypes.c_ulonglong(len(ring.moduli)),
        ]
        grid, block = self._launch_dims(func, num_threads)
        return [CUDAKernelSpec(func=func, grid=grid, block=block, shared_mem=0, fixed_args=args, arg_indices=(out_slot, key_slot))]

    def _build_random_uniform_bounded_launch(self, ring: RingSpec, out_slot: int, key_slot: int, stream_id: int, bound: int) -> list[CUDAKernelSpec]:
        if bound >= 1 << 62:
            raise ValueError("CUDA uniform bound must be less than 2^62")
        func = self._compile_file("rand.cu", f"ren_random_uniform_bounded<{ring.dtype.name}>")
        rt = self.tables.ring(ring)
        _validate_chacha_blocks(ring.n)
        num_threads = ring.n
        args = [
            ctypes.c_void_p(int(rt.primes._buf)),
            ctypes.c_void_p(int(rt.mont_p_inv._buf)),
            ctypes.c_void_p(int(rt.mont_r2._buf)),
            ctypes.c_ulonglong(stream_id),
            ctypes.c_ulonglong(bound),
            ctypes.c_ulonglong(ring.n),
            ctypes.c_ulonglong(len(ring.moduli)),
        ]
        grid, block = self._launch_dims(func, num_threads)
        return [CUDAKernelSpec(func=func, grid=grid, block=block, shared_mem=0, fixed_args=args, arg_indices=(out_slot, key_slot))]

    def _build_random_uniform_mod_q_launch(self, ring: RingSpec, out_slot: int, key_slot: int, stream_id: int) -> list[CUDAKernelSpec]:
        func = self._compile_file("rand.cu", f"ren_random_uniform_mod_q<{ring.dtype.name}>")
        rt = self.tables.ring(ring)
        num_primes = len(ring.moduli)
        num_threads = ring.n * num_primes
        _validate_chacha_blocks(num_threads)
        args = [ctypes.c_void_p(int(rt.primes._buf)), ctypes.c_ulonglong(stream_id), ctypes.c_ulonglong(ring.n), ctypes.c_ulonglong(num_primes)]
        grid, block = self._launch_dims(func, num_threads)
        return [CUDAKernelSpec(func=func, grid=grid, block=block, shared_mem=0, fixed_args=args, arg_indices=(out_slot, key_slot))]

    def _build_random_discrete_gaussian_launch(
        self, ring: RingSpec, out_slot: int, key_slot: int, stream_id: int, stdev: Fraction
    ) -> list[CUDAKernelSpec]:
        if self.tables.dists.gaussian_max_coefficient(stdev) >= 1 << 127:
            raise ValueError("Gaussian coefficient exceeds the signed 128-bit CUDA range")
        plan = self.tables.dists.discrete_gaussian(stdev)
        rt = self.tables.ring(ring)
        num_threads = ring.n
        match plan.sample_combination_table:
            case None:
                func = self._compile_file("rand.cu", f"ren_random_sample<{ring.dtype.name}, {plan.base_sample_dtype.name}>")
                _validate_chacha_blocks(ring.n)
                args = [
                    ctypes.c_void_p(int(rt.primes._buf)),
                    ctypes.c_void_p(int(rt.mont_p_inv._buf)),
                    ctypes.c_void_p(int(rt.mont_r2._buf)),
                    ctypes.c_ulonglong(stream_id),
                    ctypes.c_void_p((int(plan.base_sampler_table._buf))),
                    ctypes.c_ulonglong(ring.n),
                    ctypes.c_ulonglong(len(ring.moduli)),
                ]
                grid, block = self._launch_dims(func, num_threads)
            case Buffer():
                func = self._compile_file("rand.cu", f"ren_random_large_discrete_gaussian<{ring.dtype.name}, {plan.base_sample_dtype.name}>")
                _validate_chacha_blocks(ring.n << (plan.sample_combination_table.size - 1))
                args = [
                    ctypes.c_void_p(int(rt.primes._buf)),
                    ctypes.c_void_p(int(rt.mont_p_inv._buf)),
                    ctypes.c_void_p(int(rt.mont_r2._buf)),
                    ctypes.c_ulonglong(stream_id),
                    ctypes.c_void_p((int(plan.base_sampler_table._buf))),
                    ctypes.c_void_p((int(plan.sample_combination_table._buf))),
                    ctypes.c_ulonglong(ring.n),
                    ctypes.c_ulonglong(len(ring.moduli)),
                    ctypes.c_ulonglong(plan.sample_combination_table.size),
                ]
                # The kernel uses warp shuffle to combine base samples, so it can't use more
                # than 2^5 threads per coefficient.  Each thread generates 2 base samples.
                if plan.sample_combination_table.size < 1 or plan.sample_combination_table.size > 6:
                    raise ValueError("Number of merge steps must be between 1 and 6")
                # Block size 128 is usually a decent choice, haven't actually profiled
                block = (1 << (plan.sample_combination_table.size - 1), 1 << (8 - plan.sample_combination_table.size))
                grid = ((ring.n + block[1] - 1) // block[1],)

        return [CUDAKernelSpec(func=func, grid=grid, block=block, shared_mem=0, fixed_args=args, arg_indices=(out_slot, key_slot))]


__all__ = ["CUDABackend"]
