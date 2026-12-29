"""Capture kernel calls without running them."""

from collections.abc import Callable, Mapping
import re

from ren import tree
from ren.container import PolyContainer
from ren.device import Device
from ren.engine.jit import jit
from ren.ir import Node, Op, ParamArg
from ren.poly import Poly, realize
from ren.random import runtime_seed


type Capture = tuple[Node, list[Node], list[Node], Node | None]


def _check_name(name: str) -> str:
    if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", name):
        raise ValueError("provide an export name starting with a letter and containing only letters, digits and underscores")
    return name


def export(fn: Callable | Mapping[str, tuple[Callable, tuple]], /, *args, target: str = "c", name: str | None = None, **kwargs) -> dict[str, str]:
    """Generate one standalone C source file and header.

    Pass a function and its example arguments. To export multiple functions,
    provide a module name and map each entry name to a (function, args) pair
    where args is a tuple of positional arguments. For example,
    `export({"square": (square, (x,)), "sample": (sample, ())}, name="ops")`
    generates ren_ops_square and ren_ops_sample with shared tables and kernels.

    Each example Poly fixes the ring and domain of one input. The C caller
    supplies its value at runtime. For raw inputs, pass a buffer node with
    the desired dtype and element count. Other arguments are fixed at export time.

    Pass input buffers in the order returned by `tree.collect(args, kwargs, leaf=(Poly, Node))`.
    For C, put the inputs first in `slots[]`, followed by the C outputs.
    The header gives each slot's size in bytes. Pass scratch next, then the
    seed for randomized functions. Return `p.to("python")` to stream that
    result to a write callback instead of keeping it in a slot. Consume the
    bytes before returning from the callback.
    For CUDA, create a reusable handle and pass an array of host inputs.
    The output callback supplies writable host storage in slot order.
    It can reuse the previous buffer or return NULL to stop.

    For randomized functions, supply a fresh secret 32-byte seed from a
    cryptographic random generator on every call, even across different
    functions. All functions start at stream zero, so reusing a seed repeats
    the random stream.
    """
    name = _check_name(name if name is not None else getattr(fn, "__name__", ""))
    device = Device.canonicalize(target)
    if device == "c":
        from ren.backends.c.export import export_c as generate
    elif Device.is_cuda(device):
        from ren.backends.cuda.export import export_cuda as generate
    else:
        raise ValueError(f"unsupported export target: {target}")

    if isinstance(fn, Mapping):
        if not fn or args or kwargs:
            raise TypeError("pass a nonempty mapping with example arguments for each function")
        entries = {f"ren_{name}_{_check_name(key)}": _capture(device, f, inputs, {}) for key, (f, inputs) in fn.items()}
    else:
        entries = {f"ren_{name}": _capture(device, fn, args, kwargs)}
    return generate(name, entries)


def _capture(device: str, fn: Callable, args: tuple, kwargs: dict) -> Capture:
    if not isinstance(args, tuple):
        raise TypeError("example arguments must be a tuple")

    def call(*args, **kwargs):
        outputs = PolyContainer.polys(fn(*args, **kwargs))
        # Keep the compute device even when simplification folds an output to a constant.
        return outputs if device == "c" else [Poly(p.node.bufferize(device).copy_to_device("python")) for p in outputs]

    inputs, spec = tree.extract((args, kwargs), leaf=(Poly, Node))
    realize(*(p for p in inputs if isinstance(p, Poly)))
    args_in = []
    examples = []
    for i, p in enumerate(inputs):
        dtype, size = (p.ring.dtype, p.ring.storage_size) if isinstance(p, Poly) else (p.dtype, p.size)
        slot = Node(Op.EXTERN, dtype, arg=ParamArg(i, size, device))
        args_in.append(Node.param(i, slot))
        examples.append(Poly(slot.as_ring(p.ring, p.domain)) if isinstance(p, Poly) else slot)
    with Device.scope(device), runtime_seed(device, len(inputs)) as seed:
        args, kwargs = spec.unflatten(examples)
        linear, ret, params = jit(call).capture(args, kwargs, len(inputs) + 1)

    nodes = linear.toposort()
    if any(p.node.base not in params for p in ret) or any(n.op is Op.BUFFER for n in nodes):
        raise ValueError("pass captured buffers as explicit export arguments")

    outputs = list(params.values())
    copies = [step for step in linear.src if step.device != device]
    if any(step.body.op is not Op.STORE or step.inputs[1].device != device for step in copies):
        raise ValueError("export requires all calls to run on the target device")
    if [step.inputs[0] for step in copies] != [out for out in outputs if out.device == "python"]:
        raise ValueError("export requires host copies in output order")

    key = Node.param(seed.arg.slot, seed)
    return linear, args_in, outputs, key if key in nodes else None
