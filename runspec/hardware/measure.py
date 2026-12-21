"""
Measure achievable ceilings on one GPU and save them to measured/<host>-gpu<N>.json:
- fp16 GEMM with FP32 accumulate (torch.matmul -> cuBLAS), large square shapes
- device memory bandwidth, from a large device-to-device copy (read + write bytes)

Usage:
    CUDA_VISIBLE_DEVICES=2 /data/yqj/envs/engine/bin/python runspec/hardware/measure.py
"""

import datetime
import json
import os
import statistics
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from adapter.runinfo import physical_gpu, query_gpu
from runspec.hardware import GPUS, measured_path


def time_ms(fn, warmup: int, iters: int) -> list[float]:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    out = []
    for _ in range(iters):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        fn()
        b.record()
        b.synchronize()
        out.append(a.elapsed_time(b))
    return out


def gemm_tflops(n: int) -> float:
    x = torch.randn(n, n, device="cuda", dtype=torch.half)
    y = torch.randn(n, n, device="cuda", dtype=torch.half)
    ms = statistics.median(time_ms(lambda: torch.matmul(x, y), warmup=10, iters=30))
    return 2 * n**3 / (ms * 1e-3) / 1e12


def copy_gbps(nbytes: int) -> float:
    src = torch.empty(nbytes, device="cuda", dtype=torch.uint8)
    dst = torch.empty_like(src)
    ms = statistics.median(time_ms(lambda: dst.copy_(src), warmup=5, iters=30))
    return 2 * nbytes / (ms * 1e-3) / 1e9


def main():
    name = torch.cuda.get_device_name()
    clk0, temp0 = query_gpu()
    gemm = {n: gemm_tflops(n) for n in (4096, 8192)}
    bw = copy_gbps(1 << 30)
    clk1, temp1 = query_gpu()

    result = {
        "gpu": name,
        "physical_gpu": physical_gpu(),
        "date": datetime.datetime.now().isoformat(timespec="seconds"),
        "torch": torch.__version__,
        "tflops": {"tensor_fp16_fp32acc": round(max(gemm.values()), 1)},
        "mem_bw_gbps": round(bw, 1),
        "detail": {
            "gemm_tflops_by_n": {str(n): round(v, 1) for n, v in gemm.items()},
            "copy_bytes": 1 << 30,
            "sm_mhz": [clk0, clk1],
            "temp_c": [temp0, temp1],
        },
    }
    spec = GPUS.get(name)
    if spec:
        result["vs_datasheet"] = {
            "tensor_fp16_fp32acc": round(result["tflops"]["tensor_fp16_fp32acc"] / spec.peak_tflops["tensor_fp16_fp32acc"], 3),
            "mem_bw": round(bw / spec.mem_bw_gbps, 3),
        }
    path = measured_path(physical_gpu())
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print(json.dumps(result, indent=2, ensure_ascii=False))
    print(f"Saved: {path}")


if __name__ == "__main__":
    main()
