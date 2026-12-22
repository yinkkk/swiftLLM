"""Result files of bench/perf.py and bench/prof.py: .md tables, .csv samples, per-model JSON"""

import csv
import dataclasses
import datetime
import json
import os
import shlex
import statistics
import sys

import torch

from adapter import Adapter
from adapter.runinfo import REPO_ROOT, git_commit, physical_gpu

BASELINE_DIR = os.path.join(REPO_ROOT, "bench", "baseline")


def output_stem(out_dir: str, tag: str, suffix: str = "") -> str:
    """<out_dir>/<date>-<tag>[-suffix], with -2, -3, ... if that .md exists"""
    base = f"{datetime.date.today().isoformat()}-{tag}" + (f"-{suffix}" if suffix else "")
    stem, n = os.path.join(out_dir, base), 2
    while os.path.exists(stem + ".md"):
        stem, n = os.path.join(out_dir, f"{base}-{n}"), n + 1
    return stem


def command() -> str:
    return " ".join(shlex.quote(a) for a in sys.argv)


def header_lines(adapter: Adapter, tag: str, method: str) -> list[str]:
    return [
        f"# {tag} 性能测量",
        "",
        f"- 时间：{datetime.datetime.now().isoformat(timespec='seconds')}",
        f"- commit：{git_commit()}",
        f"- GPU：{torch.cuda.get_device_name()}（物理编号 {physical_gpu()}）",
        f"- 适配器：{type(adapter).__name__}，{json.dumps(adapter.describe(), ensure_ascii=False)}",
        f"- {method}",
        f"- 命令：`{command()}`",
        "",
    ]


def skipped_lines(skipped: list) -> list[str]:
    return ["## 跳过", ""] + [f"- {x.name}：{why}" for x, why in skipped] + [""] if skipped else []


def write_md(stem: str, lines: list[str]):
    with open(stem + ".md", "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


# ============================================================================
# Sweep (bench/perf.py)
# ============================================================================

def write_sweep(results: list[dict], skipped: list, adapter: Adapter, args) -> str:
    os.makedirs(args.out_dir, exist_ok=True)
    stem = output_stem(args.out_dir, args.tag)

    with open(stem + ".csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["case", "iter", "ms", "kept", "representative"])
        for r in results:
            for i, t in enumerate(r["times"]):
                w.writerow([r["case"].name, i, f"{t:.4f}", int(i in r["kept"]), int(i == r["rep"])])

    lines = header_lines(adapter, args.tag, f"warmup {args.warmup} 次，测量 {args.iters} 次；IQR 剔除极端值后取离中位数最近的一次")
    for kind, title in (("prefill", "Prefill"), ("decode", "Decode")):
        rows = [r for r in results if r["case"].kind == kind]
        if not rows:
            continue
        lines += [
            f"## {title}",
            "",
            "| 配置 | 样例 # | 耗时 ms | tokens/s | 保留/总数 | 保留范围 ms | SM MHz 起/止 | 温度 °C 起/止 |",
            "|---|---|---|---|---|---|---|---|",
        ]
        for r in rows:
            c, t = r["case"], r["times"]
            rep_ms = t[r["rep"]]
            kept_t = [t[i] for i in r["kept"]]
            lines.append(
                f"| {c.name} | {r['rep']} | {rep_ms:.3f} | {c.num_tokens / rep_ms * 1e3:,.0f} "
                f"| {len(kept_t)}/{len(t)} | {min(kept_t):.3f}–{max(kept_t):.3f} "
                f"| {r['clock'][0]}/{r['clock'][1]} | {r['temp'][0]}/{r['temp'][1]} |"
            )
        lines.append("")

    write_md(stem, lines + skipped_lines(skipped))
    return stem


# ============================================================================
# Generations (bench/perf.py --generate, bench/prof.py)
# ============================================================================

def write_gen(results: list[dict], skipped: list, adapter: Adapter, args, suffix: str, notes: list[str] = ()) -> str:
    """
    Timing table of the timed runs, plus what the profiled run left in the results:
    nsys commands (args.nsys) or kernel tables and -kernels.csv (r["prof"]).
    """
    os.makedirs(args.out_dir, exist_ok=True)
    stem = output_stem(args.out_dir, args.tag, suffix)
    nsys = getattr(args, "nsys", False)

    with open(stem + ".csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["gen", "run", "step", "phase", "ctx", "ms", "kept", "representative"])
        for r in results:
            g = r["gen"]
            for k, run in enumerate(r["runs"]):
                for i, t in enumerate(run):
                    w.writerow([g.name, k, i, "prefill" if i == 0 else "decode", g.prompt_len + i,
                                f"{t:.4f}", int(k in r["kept"]), int(k == r["rep"])])

    method = f"warmup {args.warmup} 次完整生成，测量 {args.iters} 次；按整次总耗时做 IQR 剔除，取离中位数最近的一次"
    lines = header_lines(adapter, args.tag, method)
    if notes:
        lines += [*notes, ""]
    lines += [
        "decode 第 i 步（从 1 数）时序列长度为 L+i。tokens/s 按 batch × 步数 / 该阶段耗时计算。",
        "",
        "| 配置 | 样例 # | 总耗时 ms | prefill ms | decode 合计 ms | decode 每步 ms 平均 / 中位数 | decode 首步/末步 ms | decode tokens/s | 保留/总数 | 总耗时保留范围 ms | SM MHz 起/止 | 温度 °C 起/止 |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in results:
        g, run = r["gen"], r["runs"][r["rep"]]
        dec = run[1:]
        totals = [sum(x) for x in r["runs"]]
        kept_t = [totals[k] for k in r["kept"]]
        dec_cols = (f"{sum(dec):.1f} | {statistics.mean(dec):.3f} / {statistics.median(dec):.3f} "
                    f"| {dec[0]:.3f}/{dec[-1]:.3f} | {g.batch * len(dec) / sum(dec) * 1e3:,.0f}") if dec else "- | - | - | -"
        lines.append(
            f"| {g.name} | {r['rep']} | {sum(run):.1f} | {run[0]:.3f} | {dec_cols} "
            f"| {len(kept_t)}/{len(totals)} | {min(kept_t):.1f}–{max(kept_t):.1f} "
            f"| {r['clock'][0]}/{r['clock'][1]} | {r['temp'][0]}/{r['temp'][1]} |"
        )
    lines.append("")

    if nsys:
        lines += ["## 查看", "", "```bash"]
        for r in results:
            g = r["gen"]
            cmd = "nsys stats --report cuda_gpu_kern_sum,nvtx_gpu_proj_sum --filter-nvtx"
            lines += [
                f"# {g.name}：整次生成 / prefill / decode 第 k 步（k 从 0 数，共 {g.gen_len} 步）",
                f"{cmd} {g.name}/0 <report>.nsys-rep",
                f"{cmd} {g.name}_prefill/0 <report>.nsys-rep",
                f"{cmd} {g.name}_decode/<k> <report>.nsys-rep",
            ]
        lines += ["```", ""]

    for r in results:
        if r.get("prof"):
            lines += kernel_tables(r)
    if any(r.get("prof") for r in results):
        with open(stem + "-kernels.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["gen", "phase", "table", "#", "name", "calls", "us"])
            for r in results:
                for phase, t in r.get("prof", {}).items():
                    for table in ("kernels", "gemm"):
                        for k, row in enumerate(t[table]):
                            w.writerow([r["gen"].name, phase, table, k, row["name"], f"{row['calls']:g}", f"{row['us']:.3f}"])

    write_md(stem, lines + skipped_lines(skipped))
    return stem


def kernel_tables(r: dict) -> list[str]:
    """Markdown tables for the torch.profiler run of one GenCase"""
    g, run = r["gen"], r["runs"][r["rep"]]
    lines = []
    for phase, t in r["prof"].items():
        if phase == "prefill":
            title, wall_ms = "prefill（整次）", run[0]
        else:
            title, wall_ms = f"decode（{g.gen_len} 步平均到每步，每步 batch 内每条序列生成 1 个 token）", statistics.mean(run[1:])
        busy_us = max(sum(row["us"] for row in t["kernels"]), 1e-9)
        lines += [
            f"## Kernel 拆分：{g.name} {title}",
            "",
            f"torch.profiler 单独跑一次完整生成采集。kernel 合计 {busy_us / 1e3:.3f} ms，"
            f"计时表代表样例里这一阶段的墙钟 {wall_ms:.3f} ms{'（decode 取各步平均）' if phase == 'decode' else ''}，"
            f"GPU 忙碌占 {busy_us / 1e3 / wall_ms:.0%}。",
            "",
            "名字过长的截断显示，完整名字按 # 在 `-kernels.csv` 里查。次数是平均到每步的调用次数，所以可能不是整数。",
            "",
            "| # | kernel | 次数 | 耗时 µs | 占 kernel 合计 |",
            "|---|---|---|---|---|",
        ]
        for k, row in enumerate(t["kernels"]):
            name = row["name"].replace("|", "\\|")
            name = name if len(name) <= 90 else name[:87] + "..."
            lines.append(f"| {k} | `{name}` | {row['calls']:g} | {row['us']:.1f} | {row['us'] / busy_us:.1%} |")
        lines += ["", "GEMM 按形状（`aten::mm`，输入 [tokens, in] x [in, out]）：", "",
                  "| 形状 | 次数 | 耗时 µs | 占 kernel 合计 |", "|---|---|---|---|"]
        for row in t["gemm"]:
            lines.append(f"| {row['name']} | {row['calls']:g} | {row['us']:.1f} | {row['us'] / busy_us:.1%} |")
        lines.append("")
    return lines


# ============================================================================
# Per-model JSON (bench/prof.py --torch), read by docs/viz/model_arch.html
# ============================================================================

def report_json(r: dict, adapter: Adapter, args, hw: dict) -> dict:
    """One GenCase's timed + profiled runs as the per-model JSON"""
    g, run = r["gen"], r["runs"][r["rep"]]
    return {
        "model": args.tag,
        "date": datetime.datetime.now().isoformat(timespec="seconds"),
        "commit": git_commit(),
        "command": command(),
        "gpu": {"name": torch.cuda.get_device_name(), "physical": physical_gpu(),
                "sm_mhz": list(r["clock"]), "temp_c": list(r["temp"])},
        "args": {"workload": dataclasses.asdict(g), "runtime": dataclasses.asdict(adapter.rt)},
        "hardware": hw,
        # Wall time from the timed runs (no profiler); per-op numbers from the profiled run
        "timing": {
            "warmup": args.warmup, "iters": args.iters, "rep": r["rep"],
            "prefill_us": run[0] * 1e3,
            "decode_step_us": statistics.mean(run[1:]) * 1e3 if run[1:] else None,
            "total_us": sum(run) * 1e3,
        },
        "phases": {phase: t["ops"] for phase, t in r["prof"].items()},
    }


def write_json(results: list[dict], adapter: Adapter, args, hw: dict) -> list[str]:
    """
    <out_dir>/<tag>.latest.json: overwritten every run (not in git).
    bench/baseline/<tag>.json: written once with --save-baseline (in git), never overwritten
    unless --overwrite-baseline. Only the first --generate spec is kept.
    """
    r = next((x for x in results if x.get("prof")), None)
    if r is None:
        return []
    if len(results) > 1:
        print(f"JSON report keeps the first spec only: {r['gen'].name}")
    rep = report_json(r, adapter, args, hw)
    paths = [os.path.join(args.out_dir, f"{args.tag}.latest.json")]
    if args.save_baseline:
        path = os.path.join(BASELINE_DIR, f"{args.tag}.json")
        if os.path.exists(path) and not args.overwrite_baseline:
            print(f"Baseline exists, not overwritten: {path} (use --overwrite-baseline)")
        else:
            paths.append(path)
    for path in paths:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(rep, f, indent=1, ensure_ascii=False)
    return paths
