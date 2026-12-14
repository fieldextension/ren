import ctypes
import hashlib
import os
from pathlib import Path
import shlex
import subprocess
import tempfile

from ren.context import CACHE_DIR, CC, CCACHE


class CCompiler:
    """
    Compiles C source to a shared library with the system C compiler.

    Compiled libraries are cached to disk by default. Disable with CCACHE=0.
    """

    def __init__(self) -> None:
        self.args = [*shlex.split(CC.value), "-shared", "-fPIC", "-O2", "-x", "c", "-"]

    def compile(self, src: str) -> ctypes.CDLL:
        """Compile C source and load the resulting shared library."""
        cache_dir = Path(CACHE_DIR.value)
        cache_dir.mkdir(parents=True, exist_ok=True)
        cache_key = hashlib.sha256("\0".join([src, *self.args]).encode()).hexdigest()[:16]
        lib_file = cache_dir / f"c_{cache_key}.so"
        if not (CCACHE and lib_file.exists()):
            with tempfile.TemporaryDirectory(dir=cache_dir) as tmp:
                out = Path(tmp) / lib_file.name
                result = subprocess.run([*self.args, "-o", str(out)], input=src.encode(), capture_output=True)
                if result.returncode != 0:
                    raise RuntimeError(f"C compilation failed:\n{result.stderr.decode()}")
                if not CCACHE:
                    return ctypes.CDLL(str(out))
                os.replace(out, lib_file)
        return ctypes.CDLL(str(lib_file))
