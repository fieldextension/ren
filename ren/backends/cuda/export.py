"""Emit CUDA driver API launchers with shared tables and compiled kernels."""

import json
from pathlib import Path
from string import Template

from ren.engine.compile import compile_linear
from ren.export import Capture
from ren.ir import Node, Op
from ren.renderer.cstyle import c_args


def _nbytes(node: Node) -> int:
    return node.size * node.dtype.itemsize


def _header(prefix: str, inputs: list[Node], outputs: list[Node], seed: Node | None, signature: str) -> str:
    sizes = "\n".join(
        f"#define {prefix}_{kind}_{i}_bytes {_nbytes(node)}"
        for kind, nodes in (("input", inputs), ("output", outputs))
        for i, node in enumerate(nodes)
    )
    if seed is not None:
        sizes += f"\n// Generate a fresh secret seed with a cryptographic RNG for each run.\n#define {prefix}_seed_bytes {_nbytes(seed)}"
    return f"""{sizes}
typedef struct {prefix} {prefix};
// Return zero on success. Each handle supports one synchronous run at a time.
int {prefix}_create(int device, {prefix} **result);
// next(ctx, slot, bytes) returns a writable host buffer or NULL to stop the run with -1.
// Slots arrive in order starting at zero. The previous copy is complete when next is called again.
{signature};
void {prefix}_destroy({prefix} *s);
"""


def _entry(prefix: str, capture: Capture, data: dict[bytes, str], template: Template) -> tuple[str, str]:
    linear, inputs, outputs, seed = capture
    linear = compile_linear(linear)
    slots = {dst: i for i, dst in enumerate(outputs)}
    buffers = [n for n in linear.toposort() if n.op in {Op.PARAM, Op.TABLE, Op.ALLOC} and n not in slots]
    pointers = {node: f"s->buffers[{i}]" for i, node in enumerate(buffers)}
    modules: dict[Node, int] = {}
    blocks: dict[tuple[Node, int], str] = {}
    init, run = [], []

    def embed(blob: bytes) -> str:
        return data.setdefault(blob, f"data_{len(data)}")

    def address(node: Node) -> str:
        storage, offset = node.buffer_view
        return pointers[storage] + (f" + {offset}" if offset else "")

    for node, ptr in pointers.items():
        init.append(f"cuMemAlloc(&{ptr}, {_nbytes(node)})")
        if node.op is Op.TABLE:
            init.append(f"cuMemcpyHtoD({ptr}, {embed(node.arg)}, {_nbytes(node)})")

    if seed is not None:
        run.append(f"cuMemcpyHtoD({address(seed)}, seed, {_nbytes(seed)})")
    for i, slot in enumerate(inputs):
        if slot in pointers:
            run.append(f"cuMemcpyHtoD({address(slot)}, inputs[{i}], {_nbytes(slot)})")

    for call in linear.src:
        body = call.body
        if body.op is Op.STORE:
            dst, src = call.inputs
            if dst in slots:
                run.append(f"read_output(next, ctx, {slots[dst]}, {address(src)}, {_nbytes(dst)})")
            else:
                run.append(f"cuMemcpyDtoD({address(dst)}, {address(src)}, {_nbytes(dst)})")
            continue
        info, binary = body.arg, body.src[-1]
        if binary not in modules:
            i = modules[binary] = len(modules)
            cubin, symbol = binary.arg
            init.append(f"cuModuleLoadData(&s->modules[{i}], {embed(cubin)})")
            init.append(f"cuModuleGetFunction(&s->functions[{i}], s->modules[{i}], {json.dumps(symbol.decode())})")
        fn = f"s->functions[{modules[binary]}]"
        if info.threads:
            key = binary, info.shared_mem
            if key not in blocks:
                block = blocks[key] = f"s->blocks[{len(blocks)}]"
                init.append(f"cuOccupancyMaxPotentialBlockSize(&(int){{0}}, &{block}, {fn}, NULL, {info.shared_mem}, 0)")
            block = blocks[key]
            dims = f"({info.threads}ULL + {block} - 1) / {block}, 1, 1, {block}, 1, 1"
        else:
            grid, block_size = (size + (1,) * (3 - len(size)) for size in (info.global_size, info.local_size))
            dims = ", ".join(map(str, (*grid, *block_size)))
        values = c_args(call, lambda n: f"(CUdeviceptr){{{address(n)}}}")
        args = ", ".join(f"&{value}" for value in values)
        run.append(f"cuLaunchKernel({fn}, {dims}, {info.shared_mem}, NULL, (void*[]){{{args}}}, NULL)")

    seed_arg = f", const unsigned char seed[{prefix}_seed_bytes]" if seed is not None else ""
    signature = f"int {prefix}_run({prefix} *s, const void *const inputs[]{seed_arg}, void *(*next)(void *, size_t slot, size_t bytes), void *ctx)"
    source = template.substitute(
        prefix=prefix,
        signature=signature,
        buffers=len(buffers),
        modules=max(1, len(modules)),
        blocks=max(1, len(blocks)),
        init="\n".join(f"  CHECK({op});" for op in init),
        run="\n".join(f"  CHECK({op});" for op in run),
    )
    return _header(prefix, inputs, outputs, seed, signature), source


def export_cuda(name: str, entries: dict[str, Capture]) -> dict[str, str]:
    template = Template(Path(__file__).with_name("entry.c.in").read_text())
    data: dict[bytes, str] = {}
    header = ["#pragma once", "#include <stddef.h>", "#ifdef __cplusplus", 'extern "C" {', "#endif"]
    functions = []
    for prefix, capture in entries.items():
        decl, body = _entry(prefix, capture, data, template)
        header.append(decl)
        functions.append(body)
    header.extend(["#ifdef __cplusplus", "}", "#endif"])

    arrays = []
    for blob, var in data.items():
        lines = (blob[i : i + 32] for i in range(0, len(blob), 32))
        literal = "\n".join('"' + "\\x" + line.hex(" ").replace(" ", "\\x") + '"' for line in lines)
        arrays.append(f"static const unsigned char {var}[] =\n{literal};")
    source = Template(Path(__file__).with_name("export.c.in").read_text()).substitute(
        name=name, data="\n".join(arrays), functions="\n".join(functions)
    )
    return {f"{name}.h": "\n".join(header) + "\n", f"{name}.c": source}
