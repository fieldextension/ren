import ctypes
from collections.abc import Sequence
from dataclasses import dataclass
import os
from typing import Any

from ren.backend import Backend
from ren.backends.python import PythonAllocator
from ren.ir.node import Node
from ren.kernel import kernel_params
from ren.random import ChaChaRng

from .compiler import CCompiler
from .renderer import CRenderer


@dataclass(frozen=True, slots=True)
class CProgram:
    """A compiled kernel called with pointers to the buffers at `slots`."""

    func: Any
    slots: tuple[int, ...]

    def __call__(self, args: Sequence[Any]) -> None:
        self.func(*(ctypes.addressof(ctypes.c_char.from_buffer(args[slot])) for slot in self.slots))


class CBackend(Backend):
    renderer = CRenderer()
    device = "c"

    def __init__(self) -> None:
        self._allocator = PythonAllocator()
        self.compiler = CCompiler()
        self._make_kernel_cache: dict[Node, CProgram] = {}
        # We can't allocate buffers in the constructor, so set default rng lazily
        self._default_rng: ChaChaRng | None = None

    @property
    def allocator(self) -> PythonAllocator:
        return self._allocator

    def synchronize(self) -> None:
        return None

    def finalize(self) -> None:
        return None

    def make_kernel(self, ast: Node) -> CProgram:
        if (program := self._make_kernel_cache.get(ast)) is None:
            nodes = tuple(ast.toposort())
            slots = tuple(p.arg.slot for p in kernel_params(nodes))
            func = getattr(self.compiler.compile(self.renderer.render(nodes)), ast.arg.name)
            func.argtypes = [ctypes.c_void_p] * len(slots)
            func.restype = None
            program = self._make_kernel_cache[ast] = CProgram(func, slots)
        return program

    def set_default_rng(self, rng: ChaChaRng):
        if not isinstance(rng, ChaChaRng):
            raise TypeError("rng must be a ChaChaRng")
        if rng.device != self.device:
            raise ValueError(f"RNG device mismatch: {rng.device} != {self.device}")
        self._default_rng = rng

    def default_rng(self) -> ChaChaRng:
        if self._default_rng is None:
            self.set_default_rng(ChaChaRng(self.device, os.urandom(ChaChaRng.seed_size)))
        assert self._default_rng is not None
        return self._default_rng
