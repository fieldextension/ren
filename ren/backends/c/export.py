"""Emit a standalone C entry point for a sequence of rendered calls."""

from ren.ir import Node, Op
from ren.ir.call import program_bindings
from ren.renderer.cstyle import c_array


def export_c(name: str, linear: Node, slots: list[Node]) -> dict[str, str]:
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
            ptr = f"slots[{base.arg.slot}]"
        else:
            ptr = "scratch"
            offset += offsets[base]
        return f"(void *)((unsigned char *){ptr} + {offset})" if offset else ptr

    sources = dict.fromkeys(call.body.src[1] for call in calls if call.body.op is Op.PROGRAM)
    entry = f"ren_{name}"
    signature = f"void {entry}(void *const slots[], void *scratch)"
    header = [
        "#pragma once",
        *(f"#define {entry}_slot{i}_bytes {n.size * n.dtype.itemsize}" for i, n in enumerate(slots)),
        f"#define {entry}_scratch_bytes {scratch}",
        f"{signature};",
    ]
    code = [f'#include "{name}.h"', "#include <string.h>"]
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
