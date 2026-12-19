from io import BytesIO
import os
from pathlib import Path
import shlex
import shutil
import subprocess

import numpy as np
import pytest

import ren
from ren.ckks import ClientLayout, decode, decrypt, encode, encrypt, export_client, keygen
from ren.context import getenv
from ren.device import Device
from ren.dtype import dtypes
from ren.poly import Poly
from tests.ckks.params import non_prefix_params, small_params


@pytest.fixture(params=["c", pytest.param("cuda", marks=pytest.mark.requires_cuda)])
def target(request):
    return Device.DEFAULT if request.param == "cuda" else "c"


def _compile(directory, target, *sources):
    cc = shlex.split(getenv("CC", "cc"))
    flags = []
    if Device.is_cuda(target):
        nvcc = shutil.which("nvcc")
        assert nvcc is not None
        flags = ["-DUSE_CUDA", f"-I{Path(nvcc).resolve().parents[1] / 'include'}", "-lcuda"]
    subprocess.run([*cc, "-std=c11", "-I.", *sorted(directory.glob("*.c")), *sources, *flags, "-lm", "-o", "caller"], cwd=directory, check=True)


def test_link_named_clients_with_generic_export(tmp_path, target):
    params = small_params()
    x = Poly(list(range(params.n)), params.highest_ring, device="python")
    for name, source in ren.export(lambda p: p, x, name="encrypt", target=target).items():
        (tmp_path / name).write_text(source)
    export_client(params, tmp_path, target=target)
    export_client(params, tmp_path, name="result", target=target, level=1)
    (tmp_path / "caller.c").write_text("""
#include "ckks.h"
#include "result.h"
#include "encrypt.h"
int main(void) { return CKKS_LEVEL == RESULT_LEVEL; }
""")
    _compile(tmp_path, target)
    subprocess.run(["./caller"], cwd=tmp_path, check=True)


@pytest.mark.parametrize(
    "params_factory,level",
    [(small_params, 4), (lambda: small_params(dtype=dtypes.uint64), 4), (non_prefix_params, 3)],
    ids=["uint32", "uint64", "offset"],
)
def test_ckks_client(tmp_path, target, params_factory, level):
    params = params_factory()
    ring = params.ring_at(level)
    rotations = {level: [1], 0: [2]}
    with keygen(params, device="python").context():
        export_client(params, tmp_path, target=target, level=level, rotations=rotations)
    layout = ClientLayout(params, tmp_path / "ckks.json")
    _compile(tmp_path, target, Path(__file__).with_name("client.c"))

    count = 3 if ring.dtype is dtypes.uint32 else ring.n // 2
    rng = np.random.default_rng(1)
    values = rng.uniform(-0.5, 0.5, ring.n // 2) + 1j * rng.uniform(-0.5, 0.5, ring.n // 2)
    with Device.scope("python"):
        ren.random.seed()
        seed = bytes(ren.random.global_rng().key.buffer.as_buffer())
        keys = keygen(params, rotations=rotations).realize()
        other = keygen(params)
        assert other.sk is not None
        with other.context(default_level=level):
            ct = encrypt(encode(-values, msg_bound=1)).realize()
        data = BytesIO()
        data.write(seed + np.uint32(count).tobytes() + values.tobytes() + os.urandom(32) + other.sk.tobytes())
        layout.write_ciphertext(data, ct)
        args = [target.split(":")[1]] if Device.is_cuda(target) else []
        result = subprocess.run(["./caller", *args], cwd=tmp_path, input=data.getvalue(), stdout=subprocess.PIPE, check=True)

        # Compare all key polynomials, including relinearization and rotation keys.
        stream = BytesIO(result.stdout)
        received = layout.read_keys(stream)
        sk, a, b, *evaluation_keys = keys.polys()
        assert [p.tobytes() for p in received.polys()] == [p.tobytes() for p in evaluation_keys]
        for poly in (sk, a, b):
            assert stream.read(poly.ring.nbytes) == poly.tobytes()
        assert received.sk is received.pk is None
        assert received.galois_keys.keys() == keys.galois_keys.keys()
        native = layout.read_ciphertext(stream)
        with received.context(default_level=level):
            rotated = native.rotate(1).realize()
        padded = np.pad(values[:count], (0, len(values) - count))
        with keys.context(default_level=level):
            np.testing.assert_allclose(decode(decrypt(native), len(values)), padded, atol=1e-7, rtol=0)
            np.testing.assert_allclose(decode(decrypt(rotated), len(values)), np.roll(padded, -1), atol=1e-7, rtol=0)
        decoded = np.frombuffer(stream.read(), dtype=np.complex128)
        np.testing.assert_allclose(decoded, np.concatenate([padded, -values]), atol=1e-7, rtol=0)
