from collections import deque
from collections.abc import Callable, Sequence
from functools import cache
from itertools import groupby
from typing import Any, Protocol

from ren.backend import GraphRunner
from ren.buffer import Buffer
from ren.device import Device
from ren.engine.codegen import lower_calls, to_program
from ren.engine.deps import compute_deps
from ren.engine.memory import plan_memory
from ren.ir import Op, spec
from ren.ir.call import buffer_bindings, get_output_slots, program_bindings
from ren.ir.node import Node
from ren.prof import trace


def resolve_buffer(node: Node, bindings: Sequence[Buffer]) -> Buffer:
    """Resolve a concrete or positional buffer expression."""
    if node.op is Op.PARAM:
        if node.arg.slot >= len(bindings):
            raise RuntimeError(f"missing execution buffer for parameter {node.arg.slot}")
        source = bindings[node.arg.slot]
        if node.device != source.device or node.size * node.dtype.itemsize != source.nbytes:
            raise ValueError(f"execution buffer {node.arg.slot} does not match its parameter")
        return source
    if node.op in {Op.AS_RING, Op.AFTER}:
        return resolve_buffer(node.src[0], bindings)
    if node.op is Op.BUFFER_VIEW:
        if node.storage_base.op is Op.BUFFER:
            return node.buffer
        return node.bind_view(resolve_buffer(node.src[0], bindings))
    if node.op is Op.BUFFER:
        return node.buffer
    if node.op is Op.ALLOC:
        raise RuntimeError("allocation has no storage yet; link the LINEAR before execution")
    raise TypeError(f"expected buffer binding, got {node.op}")


def call_buffers(call: Node, bindings: Sequence[Buffer] = ()) -> list[Buffer]:
    """Resolve the storage operands of a CALL."""
    return [src.buffer if src.op is Op.BUFFER else resolve_buffer(src, bindings) for _, src in buffer_bindings(call)]


def call_args(call: Node, get_buffer: Callable[[Node], Buffer]) -> list[Any]:
    """Resolve the operands passed to a compute kernel."""
    return [resolve_scalar(src) if param.is_scalar_param else get_buffer(src).ensure_allocated()._buf for param, src in program_bindings(call)]


def resolve_scalar(node: Node) -> int:
    if node.op in {Op.CONST, Op.CAST} and (value := node.const_val) is not None:
        return value
    raise TypeError(f"expected a scalar constant, got {node.op}")


class _Capture(Protocol):
    def add_export(self, body: Node, bindings: tuple[Node, ...]) -> None: ...


capturing: list[_Capture] = []


def schedule_queues(linear: Node, queue_for: Callable[[Node], str | None]) -> Node:
    """Group consecutive calls on one queue. Host calls stay between submissions."""
    host_writes = set()

    def queue(call: Node) -> str | None:
        if (device := queue_for(call)) is None:
            host_writes.update(call.inputs[i].storage_base for i in get_output_slots(call.body))
        # A graph stages fixed uploads when it is built, before the host runs.
        elif call.body.op is Op.COPY and call.inputs[1].storage_base in host_writes:
            return None
        return device

    steps = []
    for device, calls in groupby(linear.src, queue):
        if device is None:
            steps.extend(calls)
        else:
            steps.append(Node.linear(*calls))
    return Node.linear(*steps)


def prepare_linear(linear: Node, queue_for: Callable[[Node], str | None] | None = None) -> Node:
    """Group lowered calls before deciding which copies can share storage."""
    linear = lower_calls(linear)
    if queue_for is not None:
        linear = schedule_queues(linear, queue_for)
    return plan_memory(linear)


def compile_linear(linear: Node, queue_for: Callable[[Node], str | None] | None = None) -> Node:
    linear = prepare_linear(linear, queue_for)
    with trace("compile_programs"):
        spec.validate(linear.calls, spec.scheduled_call)
        return linear.replace(src=tuple(_compile_step(step) for step in linear.src))


def _compile_step(step: Node) -> Node:
    if step.op is Op.LINEAR:
        # Arena reuse can introduce dependencies between otherwise independent calls.
        return compute_deps(tuple(_compile_step(call) for call in step.src))
    if step.body.op is Op.COPY:
        return step
    return to_program(step.body, Device.renderer_for(step.device)).call(*step.inputs)


def bind_alloc(alloc: Node) -> Node:
    """Give this allocation its own buffer."""
    return Node.new_buffer(alloc.device, alloc.size, alloc.dtype)


def bind_extern(node: Node, bindings: Sequence[Node]) -> Node | None:
    if node.op is not Op.EXTERN:
        return None
    i = node.arg.slot
    if not 0 <= i < len(bindings) or bindings[i].storage_base.op not in {Op.BUFFER, Op.EXTERN} or bindings[i].as_extern(i) is not node:
        raise ValueError(f"missing or incompatible buffer for external slot {i}")
    return bindings[i]


@cache
def _bind_table(table: Node, device: str) -> Node:
    """Share each table across calls and independent links on the same device."""
    data = memoryview(table.arg)
    buf = Buffer(device, data.nbytes)
    if device == "python":
        buf.allocate(opaque=data)
    else:
        buf.copyin(data)
    return Node.from_buffer(buf, table.dtype)


def _operand_linker(bindings: Sequence[Node]) -> Callable[[Node, str], Node]:
    """Bind externals and arenas once per link, and tables on each consuming device."""
    allocate = cache(bind_alloc)

    @cache
    def operand(src: Node, device: str) -> Node:
        def bind(node: Node) -> Node | None:
            if node.op is Op.ALLOC:
                return allocate(node)
            if node.op is Op.TABLE:
                return _bind_table(node, device)
            return bind_extern(node, bindings)

        return src.map(bind)

    return operand


def _link_call(call: Node, operand: Callable[[Node, str], Node]) -> Node:
    device = call.device
    return call.body.call(*(operand(src, device) for src in call.inputs))


def link_linear(linear: Node, bindings: Sequence[Node] = ()) -> Node:
    """Link a flat sequence of calls for sequential execution."""
    operand = _operand_linker(bindings)
    return Node.linear(*(_link_call(call, operand) for call in linear.src))


def link_queues(linear: Node, bindings: Sequence[Buffer]) -> tuple[Node, dict[Node, GraphRunner]]:
    """Link each batch's buffers without rebuilding its dependency graph."""
    operand = _operand_linker(())
    steps, runners = [], {}
    for step in linear.src:
        if step.op is Op.CALL:
            step = _link_call(step, operand)
        elif step not in runners:
            device = step.src[0].device
            graph = Device[device].graph
            assert graph is not None
            inputs = dict.fromkeys(src for call in step.calls for _, src in buffer_bindings(call))
            buffers = {src: resolve_buffer(operand(src, device), bindings).ensure_allocated() for src in inputs}
            runners[step] = graph(step, buffers)
        steps.append(step)
    return Node.linear(*steps), runners


def run_call(call: Node, bindings: Sequence[Buffer] = ()) -> None:
    """Run a compiled CALL with its buffer arguments resolved against the current bindings."""
    body = call.body
    if body.op is Op.COPY:
        dst, src = call_buffers(call, bindings)
        dst.copy_from(src)
    else:
        kernel = Device[call.device].make_kernel(body)
        kernel(call_args(call, lambda src: resolve_buffer(src, bindings)))


def run_linear(linear: Node, bindings: Sequence[Buffer] = (), runners: dict[Node, GraphRunner] | None = None) -> None:
    """Run calls in order, releasing eager-only buffers after their last use."""
    calls = deque(linear.src)
    del linear
    for idx in range(len(calls)):
        call = calls.popleft()
        if runners and (runner := runners.get(call)) is not None:
            runner(bindings)
            continue
        with trace(f"run_call[{idx}]", device=call.device):
            run_call(call, bindings)
