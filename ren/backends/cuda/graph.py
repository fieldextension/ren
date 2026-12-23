import ctypes
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from ren.buffer import Buffer
from ren.context import DEBUG
from ren.device import Device
from ren.engine.realize import call_args, resolve_buffer
from ren.ir import Node, Op
from ren.ir.call import program_bindings

from . import api as cuda

if TYPE_CHECKING:
    from .backend import CUDABackend


def _safe_destroy(handle: Any, destroy_fn: Any) -> None:
    if handle is not None:
        try:
            destroy_fn(handle)
        except Exception:
            pass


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


class CUDAGraphRunner:
    """Replay a CUDA graph with updated kernel and copy arguments."""

    def __init__(self, linear: Node, buffers: dict[Node, Buffer]):
        # Keep graph storage alive without retaining the first replay's inputs and outputs.
        self._fixed = {buf.base for src, buf in buffers.items() if src.storage_base.op is not Op.PARAM}
        device = linear.src[0].device
        assert Device.is_cuda(device)
        self.backend = Device[device]
        self._kernel_nodes: list[_KernelNodeState] = []
        self._copy_nodes: list[_CopyNodeState] = []
        self._params: dict[int, Node] = {}
        self._copy_events: dict[CUDABackend, int] = {}
        self._staging_bufs: list[Any] = []
        self._staging_event: int | None = None
        self._graph: Any | None = None
        self._graph_exec: Any | None = None
        self._closed: bool = False

        try:
            self._build_graph(linear, buffers)
        except Exception:
            self.close()
            raise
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

    def _update_kernel_node(self, state: _KernelNodeState, addresses: dict[int, int]) -> None:
        changed = False
        for arg_pos, slot, offset in state.dynamic_args:
            addr = addresses[slot] + offset
            if state.args[arg_pos].value != addr:
                state.args[arg_pos].value = addr
                changed = True
        if changed:
            cuda.graph_exec_kernel_node_set_params(self._graph_exec, state.node, state.params)

    def _update_copy_node(self, state: _CopyNodeState, bindings: Sequence[Buffer], addresses: dict[int, int]) -> None:
        if state.src is not None:
            slot, offset = state.src
            if state.staging is not None:
                data = bindings[slot].as_buffer()
                _copy_to_host_ptr(int(state.staging), data[offset : offset + state.params.WidthInBytes])
            else:
                state.params.srcDevice = addresses[slot] + offset
        if state.dst is not None:
            slot, offset = state.dst
            state.params.dstDevice = addresses[slot] + offset
        cuda.graph_exec_memcpy_node_set_params(self._graph_exec, state.node, state.params, ctx=state.memcpy_ctx)

    def _build_graph(self, linear: Node, buffers: dict[Node, Buffer]) -> None:
        # Allocating peer buffers can change the current context.
        cuda.ctx_set_current(self.backend.context)
        src_copies: dict[CUDABackend, list[Any]] = {}
        self._graph = cuda.graph_create()
        nodes: dict[Node, Any] = {}

        for step in linear.src:
            call = step.base
            dep_nodes = [nodes[dep] for dep in step.src[1:]] if step.op is Op.AFTER else []
            if call.body.op is Op.COPY:
                dst, src = call.inputs
                node = self._add_copy_node(dep_nodes, src_copies, call, buffers[dst], buffers[src])
            else:
                node = self._add_kernel_node(dep_nodes, call, buffers)
            nodes[step] = node

        # Allow source reuse as soon as all its copies finish.
        for src_dev, copy_nodes in src_copies.items():
            event = self._copy_events[src_dev] = cuda.event_create()
            cuda.graph_add_event_record_node(self._graph, copy_nodes, event)
        self._graph_exec = cuda.graph_instantiate(self._graph, self.backend.stream)
        # Only dynamic H2D staging writes can race with an in-flight launch's DMA read.
        if any(s.staging is not None and s.src is not None for s in self._copy_nodes):
            self._staging_event = cuda.event_create()
        if DEBUG >= 1:
            print(f"graph runner: instantiated {len(linear.src)} calls ({sum(c.body.op is Op.COPY for c in linear.calls)} copies)")

    def __call__(self, bindings: Sequence[Buffer]) -> None:
        cuda.ctx_set_current(self.backend.context)
        if self._staging_event is not None:
            cuda.event_synchronize(self._staging_event)

        addresses = {}
        for slot, param in self._params.items():
            buf = resolve_buffer(param, bindings).ensure_allocated()
            if Device.is_cuda(buf.device):
                addresses[slot] = int(buf._buf)

        cuda.ctx_set_current(self.backend.context)
        for src_dev in self._copy_events:
            self.backend.wait_for(src_dev)

        for state in self._kernel_nodes:
            self._update_kernel_node(state, addresses)

        for state in self._copy_nodes:
            self._update_copy_node(state, bindings, addresses)

        cuda.graph_launch(self._graph_exec, self.backend.stream)
        if self._staging_event is not None:
            cuda.event_record(self._staging_event, self.backend.stream)
        if self._copy_events:
            for src_dev, event in self._copy_events.items():
                cuda.ctx_set_current(src_dev.context)
                cuda.stream_wait_event(src_dev.stream, event)
            cuda.ctx_set_current(self.backend.context)

    def close(self) -> None:
        if self._closed:
            return
        cuda.ctx_push_current(self.backend.context)
        try:
            self._closed = True
            self.backend._graphs.discard(self)
            _safe_destroy(self._graph_exec, cuda.graph_exec_destroy)
            _safe_destroy(self._graph, cuda.graph_destroy)
            for ptr in self._staging_bufs:
                _safe_destroy(ptr, cuda.mem_host_free)
            for event in self._copy_events.values():
                _safe_destroy(event, cuda.event_destroy)
            _safe_destroy(self._staging_event, cuda.event_destroy)
        finally:
            cuda.ctx_pop_current()

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass


__all__ = ["CUDAGraphRunner"]
