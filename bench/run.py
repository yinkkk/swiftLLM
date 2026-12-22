"""
What bench/perf.py and bench/prof.py share: common flags, loading, timed runs,
and the profiled runs. The measurement method is in docs/plan/perf_measurement.md.
"""

import argparse
import contextlib
import os
import statistics
import sys

import torch

from adapter import Adapter, adapter_class
from adapter.attribution import align, collect_steps, summarize
from adapter.profiling import STEP, gemm_rows, kernel_rows, start_profiler
from adapter.runinfo import REPO_ROOT, query_gpu
from adapter.stats import pick_representative, timed
from runspec.args import Case, GenCase
from runspec.args import cli


# ============================================================================
# Flags and loading
# ============================================================================

def add_common_args(p: argparse.ArgumentParser):
    p.add_argument("--model-path", required=True)
    p.add_argument("--model-type", default=None, help="adapter key; defaults to model_type in config.json")
    p.add_argument("--tag", default=None, help="name used in result files; defaults to the model directory name")
    p.add_argument("--warmup", type=int, default=None)
    p.add_argument("--iters", type=int, default=None)
    p.add_argument("--out-dir", default=os.path.join(REPO_ROOT, "bench", "results"))
    cli.add_runtime_args(p)


def finish_common_args(p: argparse.ArgumentParser, args: argparse.Namespace, warmup: int, iters: int):
    args.model_path = os.path.abspath(args.model_path)
    args.tag = args.tag or os.path.basename(os.path.normpath(args.model_path))
    args.warmup = warmup if args.warmup is None else args.warmup
    args.iters = iters if args.iters is None else args.iters
    if args.iters < 4:
        p.error("--iters must be >= 4 to compute quartiles")


def make_adapter(args) -> Adapter:
    try:
        cls = adapter_class(args.model_path, args.model_type)
    except KeyError as e:
        sys.exit(e.args[0])
    return cls(args.model_path, cli.runtime_args(args))


def runnable(adapter: Adapter, items: list, skipped: list) -> list:
    """Keep the Cases / GenCases the adapter can run; add (item, reason) to skipped for the others"""
    ok = []
    for x in items:
        cases = x.sizing_cases() if isinstance(x, GenCase) else [x]
        why = next((w for w in map(adapter.check, cases) if w), None)
        if why:
            skipped.append((x, why))
        else:
            ok.append(x)
    return ok


def load(adapter: Adapter, items: list) -> tuple[list, list]:
    """
    Load the model sized for all runnable items, then check again (KV blocks are
    only known after loading). Exit if nothing can run. Return (items, skipped).
    """
    skipped = []
    items = runnable(adapter, items, skipped)
    if items:
        adapter.load([c for x in items for c in (x.sizing_cases() if isinstance(x, GenCase) else [x])])
        items = runnable(adapter, items, skipped)
    if not items:
        sys.exit("Nothing runnable: " + "; ".join(f"{x.name}: {why}" for x, why in skipped))
    return items, skipped


def load_generations(adapter: Adapter, args) -> tuple[list[GenCase], list]:
    try:
        gens = cli.generations(args)
    except ValueError as e:
        sys.exit(f"--generate: {e}")
    return load(adapter, gens)


def print_skipped(skipped: list):
    for x, why in skipped:
        print(f"{x.name:24s} skipped: {why}")


# ============================================================================
# Timed runs (no profiler)
# ============================================================================

def run_case(adapter: Adapter, case: Case, warmup: int, iters: int) -> dict:
    adapter.prepare(case)
    for _ in range(warmup):
        adapter.step(case)
    torch.cuda.synchronize()

    clk0, temp0 = query_gpu()
    times = [timed(lambda: adapter.step(case)) for _ in range(iters)]
    clk1, temp1 = query_gpu()
    adapter.cleanup(case)

    rep, kept = pick_representative(times)
    return {"case": case, "times": times, "rep": rep, "kept": kept,
            "clock": (clk0, clk1), "temp": (temp0, temp1)}


def time_cases(adapter: Adapter, cases: list[Case], warmup: int, iters: int) -> list[dict]:
    results = []
    for c in cases:
        r = run_case(adapter, c, warmup, iters)
        results.append(r)
        print(f"{c.name:24s} rep #{r['rep']:<3d} {r['times'][r['rep']]:9.3f} ms  kept {len(r['kept'])}/{iters}  "
              f"SM {r['clock'][0]}/{r['clock'][1]} MHz")
    return results


@contextlib.contextmanager
def nvtx(name: str, on: bool):
    if on:
        torch.cuda.nvtx.range_push(name)
    try:
        yield
    finally:
        if on:
            torch.cuda.nvtx.range_pop()


def run_generation(adapter: Adapter, g: GenCase, nvtx_on: bool = False) -> list[float]:
    """
    One full generation. Return per-step ms, step 0 being the prefill.
    NVTX: <name> around the whole generation, <name>_prefill and <name>_decode
    around each step, so the k-th decode step is <name>_decode/k.
    """
    adapter.gen_prepare(g)
    times = []
    with nvtx(g.name, nvtx_on):
        for i in range(g.gen_len + 1):
            with nvtx(f"{g.name}_prefill" if i == 0 else f"{g.name}_decode", nvtx_on):
                times.append(timed(lambda: adapter.gen_step(g, i)))
    adapter.gen_cleanup(g)
    return times


def time_generations(adapter: Adapter, gens: list[GenCase], warmup: int, iters: int) -> list[dict]:
    """
    Warm up every spec with full generations first, so every decode length has been
    seen; then time iters generations per spec and pick one by total time.
    """
    for g in gens:
        for _ in range(warmup):
            run_generation(adapter, g)
    torch.cuda.synchronize()

    results = []
    for g in gens:
        clk0, temp0 = query_gpu()
        runs = [run_generation(adapter, g) for _ in range(iters)]
        clk1, temp1 = query_gpu()
        rep, kept = pick_representative([sum(r) for r in runs])
        r = {"gen": g, "runs": runs, "rep": rep, "kept": kept,
             "clock": (clk0, clk1), "temp": (temp0, temp1)}
        results.append(r)

        run = runs[rep]
        dec = run[1:]
        dec_str = f"decode median {statistics.median(dec):.3f} ms/step" if dec else "no decode"
        print(f"{g.name:24s} rep #{rep:<3d} total {sum(run):9.1f} ms  prefill {run[0]:8.3f} ms  {dec_str}  "
              f"kept {len(kept)}/{iters}  SM {clk0}/{clk1} MHz")
    return results


# ============================================================================
# Profiled runs (after the timed runs, never overlapping them)
# ============================================================================

def profile_nsys(adapter: Adapter, gens: list[GenCase]):
    """One generation per spec inside one cudaProfilerApi capture range, with NVTX"""
    torch.cuda.profiler.start()
    for g in gens:
        run_generation(adapter, g, nvtx_on=True)
    torch.cuda.profiler.stop()


def profile_torch(adapter: Adapter, g: GenCase, phases: list[str], ceil: dict) -> dict:
    """
    One generation with torch.profiler on the chosen phases.
    prefill: the whole prefill step; decode: all gen_len steps, averaged per step.
    Each step is wrapped in record_function(STEP) so kernels can be split by step
    and matched to the adapter's logical ops (adapter/attribution.py).
    Return {phase: {"kernels": rows, "gemm": rows, "ops": summary}}.
    """
    adapter.gen_prepare(g)
    out, prof = {}, None
    for i in range(g.gen_len + 1):
        if (i == 0 and "prefill" in phases) or (i == 1 and "decode" in phases):
            prof = start_profiler()
        if prof is not None:
            with torch.profiler.record_function(STEP):
                timed(lambda: adapter.gen_step(g, i))   # synchronize, so every kernel of the step is captured
        else:
            adapter.gen_step(g, i)
        if prof is not None and i in (0, g.gen_len):
            prof.stop()
            phase, first, steps = ("prefill", 0, 1) if i == 0 else ("decode", 1, g.gen_len)
            # prefill: prompt lengths; decode step i: context L + i
            steps_ops = [adapter.ops("prefill", [g.prompt_len] * g.batch)] if phase == "prefill" else \
                        [adapter.ops("decode", [g.prompt_len + s] * g.batch) for s in range(first, first + steps)]
            aligned = [align(st, ops) for st, ops in zip(collect_steps(prof), steps_ops)]
            out[phase] = {"kernels": kernel_rows(prof, steps), "gemm": gemm_rows(prof, steps),
                          "ops": summarize(steps_ops, aligned, ceil)}
            prof = None
    adapter.gen_cleanup(g)
    return out
