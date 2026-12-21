"""Timing and representative-sample selection (docs/plan/perf_measurement.md section 2)"""

import statistics
import time

import torch


def pick_representative(times: list[float]) -> tuple[int, list[int]]:
    """
    Drop outliers by the IQR rule, then pick the real sample closest to the
    median of the remaining ones (ties go to the earlier sample).
    Return (index of the representative sample, indices of the kept samples).
    """
    q1, _, q3 = statistics.quantiles(times, n=4, method="inclusive")
    lo, hi = q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)
    kept = [i for i, t in enumerate(times) if lo <= t <= hi]
    med = statistics.median(times[i] for i in kept)
    rep = min(kept, key=lambda i: (abs(times[i] - med), i))
    return rep, kept


def timed(fn) -> float:
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) * 1e3
