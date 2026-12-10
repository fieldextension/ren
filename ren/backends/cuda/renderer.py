from ren.ir.node import Node
from ren.renderer.cstyle import CStyleRenderer, c_array


_THREAD_IDX_1D = "blockIdx.x * blockDim.x + threadIdx.x"


class CUDARenderer(CStyleRenderer):
    def render_table(self, name: str, values, dtype: str) -> str:
        return f"__device__ constexpr {c_array(name, values, dtype)}"

    def render_load(self, ptr: str) -> str:
        return f"__ldg(&{ptr})"

    def render_bitreverse(self, x: str, bits: int) -> str:
        return f"(__brevll({x}) >> (64 - {bits}))"

    def render(self, nodes: tuple[Node, ...]) -> str:
        sink = nodes[-1]
        tables, params, lines = self.render_body(nodes)
        arrays = "\n".join(tables)
        return "\n".join([
            '#include "common.cuh"',
            arrays,
            f'extern "C" __global__ void {sink.arg.name}({params}) {{',
            f"  unsigned long long idx = {_THREAD_IDX_1D};",
            f"  if (idx >= {sink.arg.ring.storage_size}ULL) return;",
            *(f"  {line}" for line in lines),
            "}\n",
        ])
