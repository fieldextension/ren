"""Emit standalone C functions with shared kernels and tables."""

from dataclasses import replace

from ren.device import Device
from ren.engine.codegen import render_kernel
from ren.engine.compile import prepare_linear
from ren.export import Capture
from ren.ir import Node, Op
from ren.renderer.cstyle import c_args, c_array


def _entry(prefix: str, capture: Capture, programs: dict[Node, Node], data: dict[Node, str]) -> tuple[str, str]:
    linear, inputs, outputs, seed = capture
    linear = prepare_linear(linear)
    streamed = {out for out in outputs if out.device == "python"}
    slots = {slot: i for i, slot in enumerate(inputs + [out for out in outputs if out not in streamed])}
    scratch = 0
    offsets = {}
    for node in linear.toposort():
        if node.op is Op.ALLOC:
            offsets[node] = scratch
            scratch += node.size
        elif node.op is Op.TABLE:
            data.setdefault(node, f"data{len(data)}")

    def address(node: Node) -> str:
        base, offset = node.buffer_view
        if base.op is Op.TABLE:
            table = data[base]
            return f"{table} + {offset // base.dtype.itemsize}" if offset else table
        if base.op is Op.PARAM:
            ptr = "key" if base is seed else f"slots[{slots[base]}]"
        else:
            ptr = "scratch"
            offset += offsets[base]
        return f"(void *)((unsigned char *){ptr} + {offset})" if offset else ptr

    header = [
        *(f"#define {prefix}_slot{i}_bytes {n.size * n.dtype.itemsize}" for n, i in slots.items()),
        f"#define {prefix}_scratch_bytes {scratch}",
    ]
    seed_arg = ""
    if seed is not None:
        header.append("// Generate a fresh secret seed with a cryptographic RNG for each run.")
        header.append(f"#define {prefix}_seed_bytes {seed.size * seed.dtype.itemsize}")
        seed_arg = f", const unsigned char seed[{prefix}_seed_bytes]"
    args = f"void *const slots[], void *scratch{seed_arg}"
    if streamed:
        header.append("// Consume each output before write returns. A nonzero return cancels the run.")
        signature = f"int {prefix}({args}, int (*write)(void *, const void *, size_t), void *ctx)"
    else:
        signature = f"void {prefix}({args})"
    header.append(f"{signature};")

    code = [f"{signature} {{"]
    if seed is not None:
        code.extend([f"  {seed.dtype.name} key[{seed.size}];", "  memcpy(key, seed, sizeof key);"])
    for call in linear.src:
        if call.body.op is Op.STORE:
            dst, src = call.inputs
            size = dst.size * dst.dtype.itemsize
            if dst in streamed:
                code.append(f"  if (write(ctx, {address(src)}, {size})) return -1;")
            else:
                code.append(f"  memmove({address(dst)}, {address(src)}, {size});")
            continue
        body = call.body
        if body not in programs:
            if body.op is Op.SINK:
                info = replace(body.arg, name=f"kernel_{len(programs)}")
                programs[body] = render_kernel(body.replace(arg=info), Device.renderer_for("c"))
            else:
                programs[body] = body
        program = programs[body]
        args = ", ".join(c_args(program.call(*call.inputs), address))
        code.append(f"  {program.src[0].arg.name}({args});")
    if streamed:
        code.append("  return 0;")
    code.append("}")
    return "\n".join(header), "\n".join(code)


def export_c(name: str, entries: dict[str, Capture]) -> dict[str, str]:
    programs: dict[Node, Node] = {}
    data: dict[Node, str] = {}
    header, functions = ["#pragma once", "#include <stddef.h>"], []
    for prefix, capture in entries.items():
        decl, body = _entry(prefix, capture, programs, data)
        header.append(decl)
        functions.append(body)

    code = [f'#include "{name}.h"', "#include <string.h>", "#define REN_KERNEL static __attribute__((unused))"]
    code.extend(dict.fromkeys(program.src[1].arg for program in programs.values()))
    for node, table in data.items():
        assert node.dtype.fmt is not None
        values = memoryview(node.arg).cast(node.dtype.fmt)
        code.append("static const " + c_array(table, values, node.dtype.name))
    return {f"{name}.h": "\n".join(header) + "\n", f"{name}.c": "\n".join(code + functions) + "\n"}
