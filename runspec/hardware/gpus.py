"""
Datasheet numbers per GPU model. Every number cites its source; do not add
numbers from memory. Ceilings measured on our own cards live in measured/.
"""

import dataclasses


@dataclasses.dataclass(frozen=True)
class GPUSpec:
    name: str                   # as torch.cuda.get_device_name() reports it
    arch: str
    sm_count: int
    boost_mhz: int              # peak rates below assume this clock
    mem_bw_gbps: float          # GB/s, 1e9 bytes
    l2_kb: int
    peak_tflops: dict           # unit -> dense TFLOPS, see UNITS
    source: str


# Compute units an op can run on. GEMM / attention matmuls use tensor cores with
# FP32 accumulate (cuBLAS default for fp16 inputs); elementwise ops use CUDA cores.
UNITS = {
    "tensor_fp16_fp32acc": "FP16 Tensor Core, FP32 accumulate",
    "tensor_fp16_fp16acc": "FP16 Tensor Core, FP16 accumulate",
    "tensor_bf16_fp32acc": "BF16 Tensor Core, FP32 accumulate",
    "tensor_fp8_fp32acc":  "FP8 Tensor Core, FP32 accumulate",
    "tensor_int8":         "INT8 Tensor Core (TOPS)",
    "cuda_fp32":           "FP32 CUDA cores (non-tensor)",
    "cuda_fp16":           "FP16 CUDA cores (non-tensor)",
}


RTX_4090 = GPUSpec(
    name="NVIDIA GeForce RTX 4090",
    arch="Ada Lovelace (AD102, sm_89)",
    sm_count=128,
    boost_mhz=2520,
    mem_bw_gbps=1008,
    l2_kb=73728,
    peak_tflops={
        "tensor_fp16_fp32acc": 165.2,
        "tensor_fp16_fp16acc": 330.3,
        "tensor_bf16_fp32acc": 165.2,
        "tensor_fp8_fp32acc":  330.3,
        "tensor_int8":         660.6,
        "cuda_fp32":           82.6,
        "cuda_fp16":           82.6,
    },
    source="NVIDIA Ada GPU Architecture whitepaper V2.02, Appendix A "
           "(GeForce RTX 4090 Full Specifications); dense rates, sparsity excluded",
)

GPUS = {g.name: g for g in [RTX_4090]}
