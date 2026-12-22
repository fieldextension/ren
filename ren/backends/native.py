import ctypes

from ren.dtype import DType, dtypes
from ren.ir.node import Node


_SCALAR_CTYPES: dict[DType, type[ctypes._SimpleCData]] = {dtypes.int32: ctypes.c_int, dtypes.uint64: ctypes.c_ulonglong}


def kernel_argtypes(params: tuple[Node, ...]) -> tuple[type[ctypes._SimpleCData], ...]:
    return tuple(_SCALAR_CTYPES[p.dtype] if p.is_scalar_param else ctypes.c_void_p for p in params)
