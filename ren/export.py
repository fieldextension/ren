"""Capture a function's kernel calls without running them."""

from collections.abc import Callable
from dataclasses import replace
import re

from ren.container import PolyContainer
from ren.device import Device
from ren.engine.codegen import render_kernel
from ren.engine.jit import jit
from ren.engine.realize import prepare_linear
from ren.ir import Node, Op, ParamArg
from ren.ir.call import buffer_bindings
from ren.poly import Poly, realize


def export(fn: Callable, /, *args, target: str = "c", name: str | None = None, **kwargs) -> dict[str, str]:
    """Generate a standalone C source file and header for `fn`.

    Each example Poly fixes the ring and domain of one input. The C caller
    supplies its value at runtime. Other arguments are fixed at export time.

    Pass input buffers in `PolyContainer.polys(args, kwargs)` order, followed
    by one buffer per distinct output. The header gives the size of each
    slot and the scratch buffer in bytes.
    """
    if name is None:
        name = getattr(fn, "__name__", "")
    if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", name):
        raise ValueError("provide an export name starting with a letter and containing only letters, digits and underscores")
    if target != "c":
        raise ValueError(f"unsupported export target: {target}")
    from ren.backends.c.export import export_c

    linear, slots = prepare_export(fn, args, kwargs, target=target, name=name)
    return export_c(name, linear, slots)


def prepare_export(fn: Callable, args: tuple, kwargs: dict, *, target: str, name: str) -> tuple[Node, list[Node]]:
    """Return the rendered calls and their input and output slots before linking."""
    inputs, spec = PolyContainer.flatten((args, kwargs))
    realize(*inputs)
    slots = [Node(Op.EXTERN, p.ring.dtype, arg=ParamArg(i, p.ring.storage_size, target)) for i, p in enumerate(inputs)]
    with Device.scope(target):
        examples = (Poly(slot.as_ring(p.ring, p.domain)) for slot, p in zip(slots, inputs, strict=True))
        args, kwargs = spec.unflatten(examples)
        linear, ret, params = jit(fn).capture(args, kwargs, len(slots))
    slots.extend(params.values())

    def namespace(call: Node) -> Node:
        body = call.body
        if body.op is Op.COPY:
            return call
        return body.replace(arg=replace(body.arg, name=f"{name}_{body.arg.name}")).call(*call.inputs)

    linear = Node.linear(*map(namespace, linear.src))
    programs = {}
    calls = []
    for call in prepare_linear(linear).src:
        if call.device != target:
            raise ValueError("export requires all calls to run on the target device")
        if call.body.op is Op.SINK:
            body = call.body
            if body not in programs:
                info = replace(body.arg, name=f"{body.arg.name}_{len(programs)}")
                programs[body] = render_kernel(body.replace(arg=info), Device.renderer_for(target))
            call = programs[body].call(*call.inputs)
        calls.append(call)

    storage = (arg.storage_base for call in calls for _, arg in buffer_bindings(call))
    if any(p.node.base not in params for p in PolyContainer.polys(ret)) or any(n.op is Op.BUFFER for n in storage):
        raise ValueError("pass captured buffers as explicit export arguments")
    return Node.linear(*calls), slots
