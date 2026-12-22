"""CUDA kernel sources (.cu) and headers (.cuh)."""

from functools import cache
from importlib.resources import files


@cache
def get_headers() -> dict[str, str]:
    """Load all .cuh header files from this package."""
    return {item.name: load_kernel(item.name) for item in files(__package__).iterdir() if item.name.endswith(".cuh")}


@cache
def load_kernel(filename: str) -> str:
    """Load a kernel source or header by name, such as "ntt.cu"."""
    return files(__package__).joinpath(filename).read_text(encoding="utf-8")


__all__ = ["get_headers", "load_kernel"]
