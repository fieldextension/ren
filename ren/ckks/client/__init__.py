"""Generate standalone CKKS clients and read their outputs."""

import json
from pathlib import Path
from string import Template
from textwrap import fill
from typing import IO, Unpack

from ren import tables
from ren.device import Device
from ren.dtype import dtypes
from ren.export import export
from ren.ir import Node
from ren.ir.node import from_rns_limb_count
from ren.poly import Poly
from ren.random import ChaChaRng
from ren.ring import Domain, RingSpec

from .. import ckks
from .._rlwe import RLWECiphertext
from ..keys import CKKSKeySet, GaloisKeyRequest, PublicKey, SwitchKey, keygen
from ..metadata import CKKSNoiseInfo
from ..params import CKKSParams


def _read_poly(stream: IO[bytes], ring: RingSpec) -> Poly:
    return Poly.frombytes(stream.read(ring.nbytes), ring=ring, domain=Domain.NTT).realize()


class ClientLayout:
    """Read and write client data using the parameters and JSON file from the same export."""

    def __init__(self, params: CKKSParams, path: str | Path):
        layout = json.loads(Path(path).read_text())
        self.params = params
        self.ring = params.ring_at(layout["level"])
        self._keys = [(key["name"], RingSpec(params.n, tuple(key["moduli"]), params.dtype), tuple(key["digit_sizes"])) for key in layout["keys"]]

    def read_keys(self, stream: IO[bytes]) -> CKKSKeySet:
        """Read the evaluation keys in the order emitted by the keygen callback."""
        keys = {}
        for name, ring, digit_sizes in self._keys:
            digits = tuple(RLWECiphertext(_read_poly(stream, ring), _read_poly(stream, ring), CKKSNoiseInfo.unbounded()) for _ in digit_sizes)
            keys[name] = SwitchKey(digits, digit_sizes)
        return CKKSKeySet(
            self.params,
            rlk=keys.get("relinearization"),
            galois_keys={int(name.removeprefix("galois_")): key for name, key in keys.items() if name.startswith("galois_")},
            dense_to_sparse_key=keys.get("dense_to_sparse"),
            sparse_to_dense_key=keys.get("sparse_to_dense"),
        )

    def read_ciphertext(self, stream: IO[bytes]) -> ckks.Ciphertext:
        return ckks.Ciphertext(a=_read_poly(stream, self.ring), b=_read_poly(stream, self.ring), noise_info=CKKSNoiseInfo.unbounded())

    def write_ciphertext(self, stream: IO[bytes], ct: ckks.Ciphertext) -> None:
        if ct.ring != self.ring:
            raise ValueError("ciphertext ring does not match the exported client")
        result = ct.map_polys(Poly.ntt).realize()
        stream.write(result.a.tobytes())
        stream.write(result.b.tobytes())


def _ntt_input(device: str, ring: RingSpec) -> Poly:
    return Poly(Node.new_buffer(device, ring.storage_size, ring.dtype).as_ring(ring, Domain.NTT))


def _evaluation_keys(keys: CKKSKeySet) -> dict[str, SwitchKey]:
    switches = {"relinearization": keys.rlk}
    switches.update((f"galois_{elt}", key) for elt, key in sorted(keys.galois_keys.items()))
    switches.update(dense_to_sparse=keys.dense_to_sparse_key, sparse_to_dense=keys.sparse_to_dense_key)
    return {name: key for name, key in switches.items() if key is not None}


def export_client(
    params: CKKSParams,
    directory: str | Path,
    *,
    name: str = "ckks",
    target: str = "c",
    level: int | None = None,
    **request: Unpack[GaloisKeyRequest],
) -> None:
    """Write a C11 client for one ciphertext level and a fixed set of evaluation keys.

    The client uses double precision for complex slots. Pass a fresh 32-byte secret seed
    to each key generation and encryption call. The name prefixes the generated
    files and C symbols so clients for different levels can be linked together.

    Compile the generated .c files and link with -lm. For target="cuda",
    include the CUDA headers and link with -lcuda too. Use ClientLayout
    with the generated JSON file to read the evaluation keys in Python.
    """
    target = Device.canonicalize(target)
    level = params.default_level if level is None else level
    ring = params.ring_at(level)
    words = from_rns_limb_count(ring)
    noise = CKKSNoiseInfo.unbounded()
    switches: dict[str, SwitchKey] = {}

    def generate_keys():
        keys = keygen(params, **request)
        switches.update(_evaluation_keys(keys))
        # Keep the secret and public key in caller storage. Stream only evaluation keys.
        return keys.sk, keys.pk, tuple(key.to("python") if target == "c" else key for key in switches.values())

    def encrypt(pk: PublicKey, coefficients: Node):
        message = Poly(Node.coeffs_to_rns(coefficients, ring, words))
        ct = pk.encrypt(message, params, noise_info=noise)
        return ct.a.ntt(), ct.b.ntt()

    def decrypt(ct: ckks.Ciphertext, sk: Poly):
        return Poly(ckks.decrypt(ct, secret=sk).m.intt().node.from_rns())

    top = params.highest_ring
    pk = PublicKey(RLWECiphertext(_ntt_input(target, ring), _ntt_input(target, ring), noise))
    ct = ckks.Ciphertext(a=_ntt_input(target, ring), b=_ntt_input(target, ring), noise_info=noise)
    coefficients = Node.new_buffer(target, words * ring.n, dtypes.uint32)
    files = export(
        {
            "keygen": (generate_keys, ()),
            "encrypt": (encrypt, (pk, coefficients)),
            "decrypt": (decrypt, (ct, _ntt_input(target, ring))),
        },
        target=target,
        name=f"{name}_ops",
    )

    def render(filename: str, **values: object) -> str:
        return Template(Path(__file__).with_name(filename).read_text()).substitute(name=name, NAME=name.upper(), **values)

    layout = [{"name": field, "moduli": key.ring_qt.moduli, "digit_sizes": key.digit_sizes} for field, key in switches.items()]
    files[f"{name}.json"] = json.dumps({"level": level, "keys": layout}, indent=2) + "\n"

    backend = "cuda" if Device.is_cuda(target) else "c"
    if backend == "cuda":
        fields = [
            f"  struct {{ unsigned char a[{key.ring_qt.nbytes}], b[{key.ring_qt.nbytes}]; }} {field}[{len(key.digits)}];"
            for field, key in switches.items()
        ]
        api = render("cuda.h.in", fields="\n".join(fields), buffer_bytes=2 * max(key.ring_qt.nbytes for key in switches.values()))
    else:
        api = render("c.h.in")
    files[f"{name}.h"] = render(
        "ckks.h.in",
        api=api,
        n=ring.n,
        level=level,
        coeff_t=ring.dtype.name,
        key_size=top.storage_size,
        poly_size=ring.storage_size,
        seed_bytes=ChaChaRng.seed_size,
    )
    half_q = ", ".join(f"{word}u" for word in memoryview(tables.ring(ring).crt_q_half.arg).cast("I"))
    codec = render(
        "ckks.c.in",
        scale=float(params.scale(level)).hex(),
        key_offset=top.moduli.index(ring.moduli[0]) * ring.n,
        words=words,
        half_q=fill(half_q, width=150, initial_indent="  ", subsequent_indent="  "),
    )
    files[f"{name}.c"] = codec + "\n" + render(f"{backend}.c.in")

    path = Path(directory)
    path.mkdir(parents=True, exist_ok=True)
    for filename, content in files.items():
        (path / filename).write_text(content)
