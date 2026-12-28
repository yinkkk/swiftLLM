"""
Timing of the decode implementations. Same method and same result files as
bench/perf.py --generate (bench/run.py time_generations, bench/report.py write_gen),
so `--impl eager` must agree with perf.py on the same GPU.

Usage:
    CUDA_VISIBLE_DEVICES=2 /data/yqj/envs/engine/bin/python megakernel/bench.py \
        --model-path models/TinyLlama-1.1B-Chat-v1.0 --impl eager          # 1024,256,1
"""

import argparse
import os
import sys

# Replace (not prepend) the script directory: megakernel/bench.py would otherwise shadow
# bench/, which is a namespace package (no __init__.py) and so loses to a plain module
sys.path[0] = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # repo root

from bench.report import write_gen
from bench.run import add_common_args, finish_common_args, load_generations, print_skipped, time_generations
from megakernel.adapter import IMPLS, MegaLlamaAdapter
from runspec.args import cli


def parse_args():
    p = argparse.ArgumentParser(description="Timing of the decode implementations (docs/plan/megakernel.md)")
    add_common_args(p)
    cli.add_gen_args(p)
    p.add_argument("--impl", choices=list(IMPLS), default="eager")
    args = p.parse_args()
    finish_common_args(p, args, warmup=2, iters=10)
    if args.tag == os.path.basename(os.path.normpath(args.model_path)):
        args.tag = f"{args.tag}-{args.impl}"
    return args


def main():
    args = parse_args()
    adapter = MegaLlamaAdapter(args.model_path, cli.runtime_args(args), args.impl)
    gens, skipped = load_generations(adapter, args)
    results = time_generations(adapter, gens, args.warmup, args.iters)
    stem = write_gen(results, skipped, adapter, args, suffix="gen",
                     notes=[f"- 来源：`megakernel/bench.py`，decode 实现 `{args.impl}`"])
    print_skipped(skipped)
    print(f"Results: {stem}.md, {stem}.csv")


if __name__ == "__main__":
    main()
