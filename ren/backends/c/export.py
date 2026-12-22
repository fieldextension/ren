"""Emit a standalone C entry point for a sequence of rendered calls."""

from dataclasses import replace

from ren.device import Device
from ren.engine.codegen import render_kernel
from ren.engine.realize import prepare_linear
from ren.ir import Node, Op
from ren.ir.call import program_bindings
from ren.renderer.cstyle import c_array


def _render(linear: Node) -> Node:
    programs = {}
    calls = []
    for call in prepare_linear(linear).src:
        if call.body.op is Op.SINK:
            body = call.body
            if body not in programs:
                info = replace(body.arg, name=f"kernel_{len(programs)}")
                programs[body] = render_kernel(body.replace(arg=info), Device.renderer_for("c"))
            call = programs[body].call(*call.inputs)
        calls.append(call)

    return Node.linear(*calls)


def export_c(name: str, linear: Node, inputs: list[Node], outputs: list[Node], seed: Node | None) -> dict[str, str]:
    if seed is not None:
        raise ValueError("the C backend does not support random draws")
    slots = {slot: i for i, slot in enumerate(inputs + outputs)}
    linear = _render(linear)
    calls = linear.src
    nodes = linear.toposort()
    tables = [n for n in nodes if n.op is Op.TABLE]
    arenas = [n for n in nodes if n.op is Op.ALLOC]
    data = {node: f"data{i}" for i, node in enumerate(tables)}
    scratch = 0
    offsets = {}
    for arena in arenas:
        offsets[arena] = scratch
        scratch += arena.size

    def address(node: Node) -> str:
        base, offset = node.buffer_view
        if base.op is Op.TABLE:
            table = data[base]
            return f"{table} + {offset // base.dtype.itemsize}" if offset else table
        if base.op is Op.PARAM:
            ptr = f"slots[{slots[base]}]"
        else:
            ptr = "scratch"
            offset += offsets[base]
        return f"(void *)((unsigned char *){ptr} + {offset})" if offset else ptr

    sources = dict.fromkeys(call.body.src[1] for call in calls if call.body.op is Op.PROGRAM)
    entry = f"ren_{name}"
    signature = f"void {entry}(void *const slots[], void *scratch)"
    header = [
        "#pragma once",
        *(f"#define {entry}_slot{i}_bytes {n.size * n.dtype.itemsize}" for n, i in slots.items()),
        f"#define {entry}_scratch_bytes {scratch}",
        f"{signature};",
    ]
    code = [f'#include "{name}.h"', "#include <string.h>", "#define REN_KERNEL static __attribute__((unused))"]
    code.extend(src.arg for src in sources)
    for node, table in data.items():
        assert node.dtype.fmt is not None
        values = memoryview(node.arg).cast(node.dtype.fmt)
        code.append("static const " + c_array(table, values, node.dtype.name))
    code.append(f"{signature} {{")
    for call in calls:
        if call.body.op is Op.COPY:
            dst, src = call.inputs
            code.append(f"  memmove({address(dst)}, {address(src)}, {dst.size * dst.dtype.itemsize});")
        else:
            args = ", ".join(address(arg) for _, arg in program_bindings(call))
            code.append(f"  {call.body.src[0].arg.name}({args});")
    code.append("}")
    return {f"{name}.h": "\n".join(header) + "\n", f"{name}.c": "\n".join(code) + "\n"}
