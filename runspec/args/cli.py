"""Command-line flags for the inference arguments, shared by every script that runs a workload"""

import argparse

from runspec.args.runtime import RuntimeArgs
from runspec.args.workload import GEN_PRESETS, Case, GenCase, parse_gen_spec, sweep_cases


def int_list(s: str) -> list[int]:
    return [int(x) for x in s.split(",") if x]


def add_runtime_args(p: argparse.ArgumentParser):
    p.add_argument("--gpu-mem", type=float, default=RuntimeArgs.gpu_mem, help="gpu_mem_utilization")


def add_sweep_args(p: argparse.ArgumentParser):
    p.add_argument("--prefill-bs", type=int, default=1)
    p.add_argument("--prefill-lens", type=int_list, default=[128, 512, 1024, 2048])
    p.add_argument("--decode-ctx", type=int_list, default=[512, 2048])
    p.add_argument("--decode-bs", type=int_list, default=[1, 4, 16, 64, 128])


def add_gen_args(p: argparse.ArgumentParser, note: str = ""):
    p.add_argument("--generate", nargs="*", default=None, metavar="SPEC",
                   help=f"SPEC is L,T,B (prompt len, decode steps, batch) or a preset {list(GEN_PRESETS)}; "
                        f"no SPEC runs 'base' {GEN_PRESETS['base']}" + (f". {note}" if note else ""))


def runtime_args(ns: argparse.Namespace) -> RuntimeArgs:
    return RuntimeArgs(gpu_mem=ns.gpu_mem)


def sweep(ns: argparse.Namespace) -> list[Case]:
    return sweep_cases(ns.prefill_bs, ns.prefill_lens, ns.decode_ctx, ns.decode_bs)


def generations(ns: argparse.Namespace) -> list[GenCase]:
    """GenCases from --generate; ValueError on a bad SPEC"""
    return [parse_gen_spec(s) for s in ns.generate or ["base"]]
