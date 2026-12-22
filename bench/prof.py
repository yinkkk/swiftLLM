"""
Where the time goes, for real generations. Each run first times the generations
exactly like `bench/perf.py --generate` (no profiler), then profiles one more
generation per spec with one tool:

- --nsys: NVTX ranges inside one cudaProfilerApi capture range; run under nsys.
- --torch [prefill] [decode]: torch.profiler; per-kernel tables, kernels matched
  to the adapter's logical ops, and <tag>.latest.json for docs/viz/model_arch.html
  (with --save-baseline also bench/baseline/<tag>.json).

The timed runs give the wall time, the profiled run gives the breakdown: the
profiler slows the host side, so its own wall time is not used.

Usage:
    CUDA_VISIBLE_DEVICES=2 /data/yqj/envs/engine/bin/python bench/prof.py \
        --model-path models/TinyLlama-1.1B-Chat-v1.0 --torch                # 1024,256,1, prefill and decode
    CUDA_VISIBLE_DEVICES=2 nsys profile -t cuda,nvtx -c cudaProfilerApi --capture-range-end=stop \
        -o bench/nsys/<name> /data/yqj/envs/engine/bin/python bench/prof.py \
        --model-path models/TinyLlama-1.1B-Chat-v1.0 --nsys
"""

import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # repo root; `python bench/prof.py` only adds bench/

from adapter.runinfo import physical_gpu
from bench.report import write_gen, write_json
from bench.run import (add_common_args, finish_common_args, load_generations, make_adapter, print_skipped,
                       profile_nsys, profile_torch, time_generations)
from runspec.args import cli
from runspec.hardware import hardware_info, measured_path

PHASES = ["prefill", "decode"]


def parse_args():
    p = argparse.ArgumentParser(description="Timed generations plus one profiled generation (see docs/plan/perf_measurement.md)")
    add_common_args(p)
    cli.add_gen_args(p)
    tool = p.add_mutually_exclusive_group(required=True)
    tool.add_argument("--nsys", action="store_true", help="NVTX ranges and cudaProfilerStart/Stop; run under nsys -c cudaProfilerApi")
    tool.add_argument("--torch", nargs="*", choices=PHASES, default=None, metavar="PHASE",
                      help=f"torch.profiler on the given phases {PHASES}; none given means both")
    p.add_argument("--save-baseline", action="store_true",
                   help="with --torch: also write bench/baseline/<tag>.json (kept in git) if it does not exist")
    p.add_argument("--overwrite-baseline", action="store_true", help="allow --save-baseline to replace an existing baseline")
    args = p.parse_args()
    finish_common_args(p, args, warmup=2, iters=10)
    if args.torch is not None:
        args.torch = args.torch or PHASES
    if args.save_baseline and args.nsys:
        p.error("--save-baseline needs --torch")
    return args


def hardware() -> dict:
    try:
        hw = hardware_info(torch.cuda.get_device_name(), physical_gpu())
    except KeyError as e:
        sys.exit(e.args[0])
    if hw["measured"] is None:
        print(f"No measured ceilings ({measured_path(physical_gpu())}); theory uses the datasheet only. "
              f"Run runspec/hardware/measure.py to add them.")
    return hw


def main():
    args = parse_args()
    adapter = make_adapter(args)
    gens, skipped = load_generations(adapter, args)
    results = time_generations(adapter, gens, args.warmup, args.iters)

    json_paths = []
    if args.nsys:
        profile_nsys(adapter, gens)
        note = ("计时在 nsys 进程里、capture 开始之前完成，之后每个配置在 capture 里再跑一次完整生成。"
                "nsys 注入在 capture 之外也会拖慢计时（TinyLlama 64,4,1 一次对比：prefill、decode 都慢约 6–7%），"
                "耗时以 bench/perf.py 为准。")
        stem = write_gen(results, skipped, adapter, args, suffix="nsys", notes=[note])
    else:
        hw = hardware()
        for r in results:
            r["prof"] = profile_torch(adapter, r["gen"], args.torch, hw["ceilings"])
            for phase, t in r["prof"].items():
                o = t["ops"]
                print(f"{r['gen'].name:24s} torch.profiler {phase}: {len(t['kernels'])} kernels, "
                      f"{sum(x['us'] for x in t['kernels']) / 1e3:.3f} ms GPU busy" + (" per step" if phase == "decode" else "") +
                      f"; ops aligned in {o['aligned_steps']}/{o['steps']} steps" + (f", missing {o['missing']}" if o["missing"] else ""))
        json_paths = write_json(results, adapter, args, hw)
        stem = write_gen(results, skipped, adapter, args, suffix="prof")

    print_skipped(skipped)
    print(f"Results: {stem}.md, {stem}.csv" + (f", {stem}-kernels.csv" if args.torch else ""))
    for p in json_paths:
        print(f"JSON: {p}")


if __name__ == "__main__":
    main()
