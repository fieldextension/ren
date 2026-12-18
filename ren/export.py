"""Capture a function's kernel calls without running them."""

from collections.abc import Callable
import re

from ren.container import PolyContainer
from ren.device import Device
from ren.engine.jit import jit
from ren.ir import Node, Op, ParamArg
from ren.poly import Poly, realize
from ren.random import runtime_seed


def export(fn: Callable, /, *args, target: str = "c", name: str | None = None, **kwargs) -> dict[str, str]:
    """Generate a standalone C source file and header for `fn`.

    Each example Poly fixes the ring and domain of one input. The C caller
    supplies its value at runtime. Other arguments are fixed at export time.

    Pass input buffers in `PolyContainer.polys(args, kwargs)` order and provide
    one buffer per distinct output. The header gives the sizes in bytes.

    For C, put the inputs first in `slots[]`, followed by the outputs. Pass
    the scratch buffer separately. For CUDA, pass separate input and output
    arrays of host buffers. Create a handle once and reuse it across runs.

    For randomized functions, supply a fresh secret 32-byte seed from a
    cryptographic random generator on every call. All functions start at
    stream zero, so reusing a seed repeats random draws.
    """
    if name is None:
        name = getattr(fn, "__name__", "")
    if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", name):
        raise ValueError("provide an export name starting with a letter and containing only letters, digits and underscores")
    device = Device.canonicalize(target)
    if device == "c":
        from ren.backends.c.export import export_c as generate
    elif Device.is_cuda(device):
        from ren.backends.cuda.export import export_cuda as generate
    else:
        raise ValueError(f"unsupported export target: {target}")

    inputs, spec = PolyContainer.flatten((args, kwargs))
    realize(*inputs)
    slots = [Node(Op.EXTERN, p.ring.dtype, arg=ParamArg(i, p.ring.storage_size, device)) for i, p in enumerate(inputs)]
    with Device.scope(device), runtime_seed(device, len(slots)) as seed:
        examples = (Poly(slot.as_ring(p.ring, p.domain)) for slot, p in zip(slots, inputs, strict=True))
        args, kwargs = spec.unflatten(examples)
        linear, ret, params = jit(fn).capture(args, kwargs, len(slots) + 1)

    if any(call.device != device for call in linear.src):
        raise ValueError("export requires all calls to run on the target device")
    nodes = linear.toposort()
    if any(p.node.base not in params for p in PolyContainer.polys(ret)) or any(n.op is Op.BUFFER for n in nodes):
        raise ValueError("pass captured buffers as explicit export arguments")

    args_in = [Node.param(i, slot) for i, slot in enumerate(slots)]
    key = Node.param(seed.arg.slot, seed)
    return generate(name, linear, args_in, list(params.values()), key if key in nodes else None)
