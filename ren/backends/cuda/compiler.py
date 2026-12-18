from functools import cache
import hashlib
from pathlib import Path

from ren.context import CCACHE, CACHE_DIR, DEBUG, getenv
from ren.prof import trace

from .kernels import get_headers


class CUDACompiler:
    """
    Compile CUDA C for the target architecture using Ren's packaged headers.

    Compiled CUBIN is cached to disk by default. Disable with CCACHE=0.
    """

    def __init__(self, arch: str, *, debug: bool = False):
        self.opts = [f"--gpu-architecture={arch}", "--minimal", "--device-int128", "--std=c++17", f"-DDEBUG={int(debug)}"]
        if getenv("LINEINFO"):
            self.opts.append("--generate-line-info")

    def _cache_key(self, src: str, name: str) -> str:
        """Compute cache key from source, lowered-name expression, headers, and compiler options."""
        h = hashlib.sha256()
        h.update(src.encode())
        h.update(name.encode())
        for k, v in sorted(get_headers().items()):
            h.update(k.encode())
            h.update(v.encode())
        for opt in self.opts:
            h.update(opt.encode())
        return h.hexdigest()[:16]

    @cache
    def compile(self, src: str, name: str) -> tuple[bytes, bytes]:
        """Compile CUDA source to CUBIN and lowered symbol name, using disk cache if enabled."""
        expression = f"&{name}"
        path = Path(CACHE_DIR.value) / f"cubin_{self._cache_key(src, expression)}"
        cubin_file, name_file = path.with_suffix(".cubin"), path.with_suffix(".name")
        if CCACHE and cubin_file.exists() and name_file.exists():
            cubin, lowered_name = cubin_file.read_bytes(), name_file.read_bytes()
        else:
            from . import api as cuda

            with trace("nvrtc.compile", device="cuda"):
                cubin, lowered_name = cuda.nvrtc_compile_to_cubin(src, self.opts, name=expression, headers=get_headers())
            if CCACHE:
                path.parent.mkdir(parents=True, exist_ok=True)
                cubin_file.write_bytes(cubin)
                name_file.write_bytes(lowered_name)
        if DEBUG >= 1:
            print(f"compiled kernel: name={name} lowered={lowered_name.decode()}")
        if DEBUG >= 2:
            print(src)
        return cubin, lowered_name


__all__ = ["CUDACompiler"]
