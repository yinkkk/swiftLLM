"""Per-kernel GPU time from torch.profiler (CUPTI). Kernel durations are reliable; wall time under the profiler is not."""

import torch
from torch.profiler import ProfilerActivity, profile

# record_function name wrapped around each profiled forward step. The profiler also
# emits it as a GPU-side annotation spanning the step, which is not a kernel.
STEP = "swiftllm_step"


def start_profiler():
    prof = profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], record_shapes=True)
    prof.start()
    return prof


def kernel_rows(prof, steps: int = 1) -> list[dict]:
    """GPU kernels and memcpys, slowest first; calls and time averaged over `steps`"""
    rows = [
        {"name": e.key, "calls": e.count / steps, "us": e.self_device_time_total / steps}
        for e in prof.key_averages()
        if e.device_type == torch.autograd.DeviceType.CUDA and e.key != STEP
    ]
    return sorted(rows, key=lambda r: -r["us"])


def gemm_rows(prof, steps: int = 1) -> list[dict]:
    """
    aten::mm grouped by input shapes, slowest first. F.linear on a 2-D input
    lowers to aten::mm(x, w.t()), so shapes read [tokens, in] x [in, out].
    Uses aten::mm's self device time: aten::linear's total double counts in torch 2.11.
    """
    rows = [
        {"name": " x ".join(str(s) for s in e.input_shapes if s), "calls": e.count / steps, "us": e.self_device_time_total / steps}
        for e in prof.key_averages(group_by_input_shape=True)
        if e.key == "aten::mm"
    ]
    return sorted(rows, key=lambda r: -r["us"])
