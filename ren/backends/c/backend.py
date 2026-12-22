import ctypes
from collections.abc import Sequence
from dataclasses import dataclass
from functools import cache
import tempfile
from typing import Any

from ren.backend import Backend
from ren.backends.python import PythonAllocator
from ren.ir.node import Node


@dataclass(frozen=True, slots=True)
class CProgram:
    """Call a compiled C function with buffer pointers and scalars in signature order."""

    func: Any

    def __call__(self, args: Sequence[memoryview | int]) -> None:
        self.func(*(arg if isinstance(arg, int) else ctypes.addressof(ctypes.c_char.from_buffer(arg)) for arg in args))


class CBackend(Backend):
    device = "c"

    def __init__(self) -> None:
        self._allocator = PythonAllocator()
        self._make_kernel_cache: dict[Node, CProgram] = {}

    @property
    def allocator(self) -> PythonAllocator:
        return self._allocator

    def synchronize(self) -> None:
        return None

    def finalize(self) -> None:
        return None

    def make_kernel(self, body: Node) -> CProgram:
        if (program := self._make_kernel_cache.get(body)) is None:
            sink, _, binary = body.src
            func = getattr(self._library(binary.arg), sink.arg.name)
            func.argtypes = [ctypes.c_uint64 if p.is_scalar_param else ctypes.c_void_p for p in body.arg.params]
            func.restype = None
            program = self._make_kernel_cache[body] = CProgram(func)
        return program

    @staticmethod
    @cache
    def _library(binary: bytes) -> ctypes.CDLL:
        with tempfile.NamedTemporaryFile(suffix=".so") as f:
            f.write(binary)
            f.flush()
            return ctypes.CDLL(f.name)
