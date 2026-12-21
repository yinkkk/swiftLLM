"""Roofline: the lower bound of an op's time from its FLOPs and bytes"""

from runspec.hardware.gpus import GPUSpec


def ceilings(spec: GPUSpec, measured: dict | None = None) -> dict:
    """
    {"datasheet": {...}, "measured": {...} or None}; each has
    tflops (unit -> TFLOPS) and mem_bw_gbps.
    """
    out = {"datasheet": {"tflops": dict(spec.peak_tflops), "mem_bw_gbps": spec.mem_bw_gbps}, "measured": None}
    if measured:
        # Units that were not measured fall back to the datasheet
        out["measured"] = {"tflops": {**spec.peak_tflops, **measured["tflops"]}, "mem_bw_gbps": measured["mem_bw_gbps"]}
    return out


def bound(flops: float, nbytes: float, unit: str | None, ceiling: dict) -> dict:
    """
    Time lower bound in µs = max(flops / peak, bytes / bandwidth), and which side bounds it.
    unit None means the op has no meaningful compute (copies, gathers).
    """
    t_mem = nbytes / (ceiling["mem_bw_gbps"] * 1e9) * 1e6
    t_comp = 0.0
    if unit is not None and flops:
        peak = ceiling["tflops"].get(unit)
        t_comp = flops / (peak * 1e12) * 1e6 if peak else 0.0
    return {
        "us": max(t_mem, t_comp),
        "compute_us": t_comp,
        "memory_us": t_mem,
        "bound": "compute" if t_comp > t_mem else "memory",
        "intensity": flops / nbytes if nbytes else None,     # FLOP / byte
    }
