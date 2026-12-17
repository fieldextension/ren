import ctypes
import traceback
import warnings
from collections.abc import Sequence
from collections import defaultdict
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from ren.buffer import Buffer
from ren.context import DEBUG
from ren.device import Device
from ren.engine.realize import call_args, copy_buffers, resolve_buffer, run_call
from ren.ir import Node, Op
from ren.ir.call import buffer_bindings, program_bindings

from . import api as cuda
from .deps import compute_deps
from .queue import Signal

if TYPE_CHECKING:
    from .backend import CUDABackend


def _safe_destroy(handle: Any, destroy_fn: Any) -> None:
    if handle is not None:
        try:
            destroy_fn(handle)
        except Exception:
            pass


def _queue_id(call: Node) -> int:
    return 1 if call.body.op is Op.COPY else 0


def _build_queue_sync(
    calls: Sequence[Node], deps: list[list[int]], queue_ids: list[int]
) -> tuple[list[list[Signal]], list[Signal | None], list[Signal]]:
    """Build cross-queue wait/signal sets using per-queue high-water marks."""
    queue_access: defaultdict[int, defaultdict[int, int]] = defaultdict(lambda: defaultdict(lambda: -1))
    needs_signal: set[int] = set()
    raw_waits: list[list[int]] = [[] for _ in calls]

    for idx, my_deps in enumerate(deps):
        my_q = queue_ids[idx]
        waits: list[int] = []
        for dep_idx in my_deps:
            dep_q = queue_ids[dep_idx]
            if dep_q != my_q and queue_access[my_q][dep_q] < dep_idx:
                waits.append(dep_idx)
                queue_access[my_q][dep_q] = dep_idx
                needs_signal.add(dep_idx)
        raw_waits[idx] = waits

    sig_map = {uid: Signal() for uid in needs_signal}
    unit_signals: list[Signal | None] = [sig_map.get(i) for i in range(len(calls))]
    unit_waits: list[list[Signal]] = [[sig_map[d] for d in ws] for ws in raw_waits]
    return unit_waits, unit_signals, list(sig_map.values())


def _copy_to_host_ptr(dst_ptr: int, src: memoryview) -> None:
    nbytes = src.nbytes
    if nbytes == 0:
        return
    if src.contiguous and not src.readonly:
        src_ptr = ctypes.addressof(ctypes.c_char.from_buffer(src))
        ctypes.memmove(dst_ptr, src_ptr, nbytes)
    else:
        ctypes.memmove(dst_ptr, bytes(src), nbytes)


@dataclass(slots=True)
class _KernelNodeState:
    node: Any
    params: Any
    param_array: Any  # prevent GC of pointer chain that kernelParams references
    args: list[Any]  # Keep the cells referenced by the kernel parameters alive.
    dynamic_args: list[tuple[int, int, int]]  # argument index, slot, byte offset


@dataclass(slots=True)
class _CopyNodeState:
    node: Any
    params: Any
    staging: Any | None
    memcpy_ctx: Any | None
    dst: tuple[int, int] | None
    src: tuple[int, int] | None


class CUDAQueueGraphRunner:
    """Dual-mode CUDA runner: queue (streams + events) or graph (CUDA graph + selective param updates)."""

    def __init__(self, linear: Node, bindings: list[Buffer]):
        calls = linear.src
        if not calls:
            raise ValueError("empty execution plan")

        device = calls[0].device
        assert Device.is_cuda(device), f"{device!r} is not a CUDA device"
        self.backend: CUDABackend = Device[device]
        inputs = dict.fromkeys(src for call in calls for _, src in buffer_bindings(call))
        # Peer allocation can change the current context. Allocate before selecting the graph's context.
        buffers = {src: resolve_buffer(src, bindings).ensure_allocated() for src in inputs}

        self.calls = calls
        deps = compute_deps(calls, buffers)
        self._owned_signals: list[Signal] = []
        self._kernel_nodes: list[_KernelNodeState] = []
        self._copy_nodes: list[_CopyNodeState] = []
        self._params: dict[int, Node] = {}
        self._copy_signals: dict[CUDABackend, Signal] = {}
        self._staging_bufs: list[Any] = []
        self._staging_event: Signal | None = None
        self._graph: Any | None = None
        self._graph_exec: Any | None = None
        self._closed: bool = False

        self._try_build_graph(buffers, deps)
        if self._graph_exec is None:
            self.queue_ids = [_queue_id(call) for call in calls]
            self._has_copy_ops = 1 in self.queue_ids
            self.unit_waits, self.unit_signals, signals = _build_queue_sync(calls, deps, self.queue_ids)
            self._owned_signals.extend(signals)
            if self._has_copy_ops:
                self._entry_signal = Signal()
                self._exit_signal = Signal()
                self._owned_signals.extend([self._entry_signal, self._exit_signal])

        self.backend._graphs.add(self)

    def _binding(self, operand: Node) -> tuple[int, int] | None:
        base, offset = operand.buffer_view
        if base.op is not Op.PARAM:
            return None
        self._params[base.arg.slot] = base
        return base.arg.slot, offset

    def _add_kernel_node(self, dep_nodes: list[Any], call: Node, buffers: dict[Node, Buffer]) -> Any:
        program = self.backend.make_kernel(call.body)
        # Keep these pointer cells alive so replay can update the graph node's arguments.
        args = program.args(call_args(call, buffers.__getitem__))
        params, param_array = cuda.make_kernel_node_params(program.func, program.grid, program.block, args, program.shared_mem)
        node = cuda.graph_add_kernel_node(self._graph, dep_nodes, params)
        dynamic_args = [
            (arg_pos, *location)
            for arg_pos, (param, binding) in enumerate(program_bindings(call))
            if not param.is_scalar_param and (location := self._binding(binding)) is not None
        ]
        # CUDA copies arguments when adding the node; retain only state needed for replay updates.
        if dynamic_args:
            self._kernel_nodes.append(_KernelNodeState(node=node, params=params, param_array=param_array, args=args, dynamic_args=dynamic_args))
        return node

    def _add_copy_node(self, dep_nodes: list[Any], src_copies: dict[CUDABackend, list[Any]], call: Node, dst: Buffer, src: Buffer) -> Any:
        dst_binding, src_binding = map(self._binding, call.inputs)

        staging = None
        src_dev = Device[src.device] if Device.is_cuda(src.device) else self.backend
        memcpy_ctx = src_dev.context
        if Device.is_cuda(src.device):
            params = cuda.make_memcpy_dtod_params(int(dst._buf), int(src._buf), dst.nbytes)
        else:
            staging = cuda.mem_host_alloc(dst.nbytes)
            self._staging_bufs.append(staging)
            _copy_to_host_ptr(int(staging), src.as_buffer())
            params = cuda.make_memcpy_htod_params(int(dst._buf), int(staging), dst.nbytes)

        node = cuda.graph_add_memcpy_node(self._graph, dep_nodes, params, ctx=memcpy_ctx)
        if src_dev is not self.backend:
            src_copies.setdefault(src_dev, []).append(node)
        if dst_binding is not None or src_binding is not None:
            self._copy_nodes.append(
                _CopyNodeState(node=node, params=params, staging=staging, memcpy_ctx=memcpy_ctx, dst=dst_binding, src=src_binding)
            )
        return node

    def _destroy_graph(self) -> None:
        _safe_destroy(self._graph_exec, cuda.graph_exec_destroy)
        _safe_destroy(self._graph, cuda.graph_destroy)
        self._graph_exec = self._graph = None
        for ptr in self._staging_bufs:
            _safe_destroy(ptr, cuda.mem_host_free)
        self._staging_bufs.clear()
        self._kernel_nodes.clear()
        self._copy_nodes.clear()
        self._params.clear()
        self._copy_signals.clear()

    def _update_kernel_node(self, state: _KernelNodeState, addresses: dict[int, int]) -> None:
        changed = False
        for arg_pos, slot, offset in state.dynamic_args:
            addr = addresses[slot] + offset
            if state.args[arg_pos].value != addr:
                state.args[arg_pos].value = addr
                changed = True
        if changed:
            cuda.graph_exec_kernel_node_set_params(self._graph_exec, state.node, state.params)

    def _update_copy_node(self, state: _CopyNodeState, buffers: dict[int, Buffer], addresses: dict[int, int]) -> None:
        if state.src is not None:
            slot, offset = state.src
            if state.staging is not None:
                data = buffers[slot].as_buffer()
                _copy_to_host_ptr(int(state.staging), data[offset : offset + state.params.WidthInBytes])
            else:
                state.params.srcDevice = addresses[slot] + offset
        if state.dst is not None:
            slot, offset = state.dst
            state.params.dstDevice = addresses[slot] + offset
        cuda.graph_exec_memcpy_node_set_params(self._graph_exec, state.node, state.params, ctx=state.memcpy_ctx)

    def _try_build_graph(self, buffers: dict[Node, Buffer], deps: list[list[int]]) -> None:
        cuda.ctx_set_current(self.backend.context)
        src_copies: dict[CUDABackend, list[Any]] = {}
        try:
            self._graph = cuda.graph_create()
            unit_nodes: list[Any] = []

            for idx, call in enumerate(self.calls):
                dep_nodes = [unit_nodes[d] for d in deps[idx]]
                if call.body.op is Op.COPY:
                    dst, src = call.inputs
                    node = self._add_copy_node(dep_nodes, src_copies, call, buffers[dst], buffers[src])
                else:
                    node = self._add_kernel_node(dep_nodes, call, buffers)
                unit_nodes.append(node)

            # Allow source reuse as soon as all its copies finish.
            for src_dev, copy_nodes in src_copies.items():
                sig = Signal()
                self._copy_signals[src_dev] = sig
                self._owned_signals.append(sig)
                cuda.graph_add_event_record_node(self._graph, copy_nodes, sig._event)
            self._graph_exec = cuda.graph_instantiate(self._graph, self.backend.compute_queue.stream)
            # Only dynamic H2D staging writes can race with an in-flight launch's DMA read.
            if any(s.staging is not None and s.src is not None for s in self._copy_nodes):
                self._staging_event = Signal()
                self._owned_signals.append(self._staging_event)
                self._staging_event.record(self.backend.compute_queue.stream)
            if DEBUG >= 1:
                print(f"graph runner: instantiated {len(self.calls)} calls ({sum(c.body.op is Op.COPY for c in self.calls)} copies)")
        except Exception as e:
            tb = traceback.format_exc()
            warnings.warn(f"CUDA graph construction failed, falling back to queue mode: {e}\n{tb}", stacklevel=2)
            self._destroy_graph()

    def _dispatch_copy_queue(self, dst: Buffer, src: Buffer) -> None:
        if not Device.is_cuda(src.device):
            self.backend.allocator._enqueue_copyin(dst._buf, src.as_buffer())
            return
        src_dev = Device[src.device]
        if src_dev is not self.backend:
            cuda.ctx_set_current(src_dev.context)
            src_dev.compute_queue.signal(src_dev._compute_signal)
            cuda.ctx_set_current(self.backend.context)
            self.backend.copy_queue.wait(src_dev._compute_signal)
        self.backend.copy_queue.copy_dtod(int(dst._buf), int(src._buf), dst.nbytes)
        if src_dev is not self.backend:
            self.backend.copy_queue.signal(self.backend._copy_signal)
            cuda.ctx_set_current(src_dev.context)
            src_dev.compute_queue.wait(self.backend._copy_signal)
            cuda.ctx_set_current(self.backend.context)

    def _run_queue(self, bindings: list[Buffer]) -> None:
        cuda.ctx_set_current(self.backend.context)
        queues = (self.backend.compute_queue, self.backend.copy_queue)

        if self._has_copy_ops:
            self.backend.compute_queue.signal(self._entry_signal)
            self.backend.copy_queue.wait(self._entry_signal)

        for idx, call in enumerate(self.calls):
            q = queues[self.queue_ids[idx]]
            for sig in self.unit_waits[idx]:
                q.wait(sig)

            if call.body.op is Op.COPY:
                self._dispatch_copy_queue(*copy_buffers(call, bindings))
            else:
                run_call(call, bindings)

            if (sig := self.unit_signals[idx]) is not None:
                q.signal(sig)

        if self._has_copy_ops:
            self.backend.copy_queue.signal(self._exit_signal)
            self.backend.compute_queue.wait(self._exit_signal)

    def _run_graph(self, bindings: list[Buffer]) -> None:
        assert self._graph_exec is not None
        cuda.ctx_set_current(self.backend.context)
        if self._staging_event is not None:
            self._staging_event.synchronize()

        buffers = {slot: resolve_buffer(param, bindings).ensure_allocated() for slot, param in self._params.items()}
        addresses = {slot: int(buf._buf) for slot, buf in buffers.items() if Device.is_cuda(buf.device)}

        for src_dev in self._copy_signals:
            cuda.ctx_set_current(src_dev.context)
            src_dev.compute_queue.signal(src_dev._compute_signal)

        cuda.ctx_set_current(self.backend.context)
        for src_dev in self._copy_signals:
            self.backend.compute_queue.wait(src_dev._compute_signal)

        for state in self._kernel_nodes:
            self._update_kernel_node(state, addresses)

        for state in self._copy_nodes:
            self._update_copy_node(state, buffers, addresses)

        cuda.graph_launch(self._graph_exec, self.backend.compute_queue.stream)
        if self._staging_event is not None:
            self._staging_event.record(self.backend.compute_queue.stream)
        if self._copy_signals:
            for src_dev, sig in self._copy_signals.items():
                cuda.ctx_set_current(src_dev.context)
                src_dev.compute_queue.wait(sig)
            cuda.ctx_set_current(self.backend.context)

    def __call__(self, bindings: list[Buffer]) -> None:
        if self._graph_exec is not None:
            self._run_graph(bindings)
        else:
            self._run_queue(bindings)

    def close(self) -> None:
        if self._closed:
            return
        cuda.ctx_push_current(self.backend.context)
        try:
            self._closed = True
            self.backend._graphs.discard(self)
            self._destroy_graph()
            for sig in self._owned_signals:
                _safe_destroy(sig, Signal.close)
            self._owned_signals.clear()
        finally:
            cuda.ctx_pop_current()

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass


__all__ = ["CUDAQueueGraphRunner"]
