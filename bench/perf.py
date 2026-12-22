"""
Single-GPU timing benchmark, no profiler attached. The measurement method is in
docs/plan/perf_measurement.md; where the time goes is bench/prof.py's job.

Model-specific parts live in adapter/<family>/ (see adapter/__init__.py); this
script should not need to change for a new model family.

Two modes:
- Sweep (default): time isolated prefill / decode steps over a grid of
  batch sizes and lengths.
- Generate (--generate): time real generations, one prefill followed by
  T decode steps that feed back the sampled tokens.

Usage:
    CUDA_VISIBLE_DEVICES=2 /data/yqj/envs/engine/bin/python bench/perf.py \
        --model-path models/TinyLlama-1.1B-Chat-v1.0
    CUDA_VISIBLE_DEVICES=2 /data/yqj/envs/engine/bin/python bench/perf.py \
        --model-path models/TinyLlama-1.1B-Chat-v1.0 --generate          # 1024,256,1
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # repo root; `python bench/perf.py` only adds bench/

from bench.report import write_gen, write_sweep
from bench.run import (add_common_args, finish_common_args, load, load_generations, make_adapter,
                       print_skipped, time_cases, time_generations)
from runspec.args import cli


def parse_args():
    p = argparse.ArgumentParser(description="Single-GPU timing benchmark (see docs/plan/perf_measurement.md)")
    add_common_args(p)
    cli.add_sweep_args(p)
    cli.add_gen_args(p, note="Switches from the sweep to generate mode")
    args = p.parse_args()
    gen = args.generate is not None
    # warmup / iters: per case for the sweep, full generations for --generate
    finish_common_args(p, args, warmup=2 if gen else 5, iters=10 if gen else 30)
    return args


def main():
    args = parse_args()
    adapter = make_adapter(args)

    if args.generate is None:
        cases, skipped = load(adapter, cli.sweep(args))
        results = time_cases(adapter, cases, args.warmup, args.iters)
        stem = write_sweep(results, skipped, adapter, args)
    else:
        gens, skipped = load_generations(adapter, args)
        results = time_generations(adapter, gens, args.warmup, args.iters)
        stem = write_gen(results, skipped, adapter, args, suffix="gen")

    print_skipped(skipped)
    print(f"Results: {stem}.md, {stem}.csv")


if __name__ == "__main__":
    main()
