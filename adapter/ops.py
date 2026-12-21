"""
Logical ops: the unit that theory and measurement are compared on.

An adapter lists, for one forward step, the ops it runs in launch order, each
with its FLOPs, bytes and the kernels it is expected to launch. Measured kernels
are matched to these ops by launch order (adapter/attribution.py), so the model
code needs no annotation.
"""

import dataclasses


@dataclasses.dataclass(frozen=True)
class Op:
    name: str                   # logical op, same across layers, e.g. "q_proj"
    module: str                 # module key in docs/viz/model_arch.html: embed / norm / attn / rope / mlp / lmhead
    unit: str | None            # compute unit for the roofline (runspec.hardware.UNITS); None = data movement only
    flops: float
    bytes: float
    kernels: tuple[str, ...]    # regexes of the kernels it launches, in order
    lead: str | None = None     # regex of optional kernels launched right before it (e.g. cuBLAS workspace memset)
    extra: str | None = None    # regex of optional kernels launched right after it (e.g. cuBLAS splitKreduce)
    before_next: bool = False   # match the last candidate kernel right before the next op instead of the first one
    layer: int | None = None


GEMM = r"gemm|gemv|Kernel2|xmma"
GEMM_LEAD = r"^Memset"
GEMM_EXTRA = r"splitKreduce"


def gemm(name: str, module: str, m: int, k: int, n: int, dtype_bytes: float, unit: str, layer=None) -> Op:
    """y[m, n] = x[m, k] @ w[n, k]^T: read x and w, write y"""
    return Op(name, module, unit, 2 * m * k * n, dtype_bytes * (m * k + n * k + m * n),
              (GEMM,), lead=GEMM_LEAD, extra=GEMM_EXTRA, layer=layer)
