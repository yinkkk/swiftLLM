"""
Single-GPU prefill / decode benchmark. The measurement method is described in
docs/plan/perf_measurement.md.

The script has two parts:
- Core (model independent): build cases, warmup, time, drop outliers, pick a
  representative sample, NVTX ranges for nsys, write results.
- Adapters (one per model family, in adapter/<family>/): load the model, tell
  whether a case can run, run one prefill / decode step, clean up.

To support a new model family, add an adapter under adapter/ (see
adapter/__init__.py). This script should not need to change.

Two modes:
- Sweep (default): time isolated prefill / decode steps over a grid of
  batch sizes and lengths.
- Generate (--generate): time real generations, one prefill followed by
  T decode steps that feed back the sampled tokens. Under --nsys exactly one
  generation per spec is recorded.

Usage:
    CUDA_VISIBLE_DEVICES=2 /data/yqj/envs/engine/bin/python bench/perf.py \
        --model-path models/TinyLlama-1.1B-Chat-v1.0
    CUDA_VISIBLE_DEVICES=2 /data/yqj/envs/engine/bin/python bench/perf.py \
        --model-path models/TinyLlama-1.1B-Chat-v1.0 --generate          # 1024,256,1
"""

import argparse
import csv
import dataclasses
import datetime
import json
import os
import shlex
import statistics
import sys

import torch

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)   # `python bench/perf.py` only puts bench/ on sys.path

from adapter import Adapter, adapter_class
from adapter.runinfo import git_commit, physical_gpu, query_gpu
from adapter.attribution import align, collect_steps, summarize
from adapter.profiling import STEP, gemm_rows, kernel_rows, start_profiler
from adapter.stats import pick_representative, timed
from runspec.args import GEN_PRESETS, Case, GenCase, RuntimeArgs, parse_gen_spec, sweep_cases
from runspec.hardware import GPUS, ceilings, load_measured, measured_path


# ============================================================================
# Core: running cases
# ============================================================================

def timed_step(adapter: Adapter, case: Case) -> float:
    return timed(lambda: adapter.step(case))


def run_case(adapter: Adapter, case: Case, args) -> dict:
    adapter.prepare(case)

    if args.nsys:
        torch.cuda.nvtx.range_push("warmup")
    for _ in range(args.warmup):
        adapter.step(case)
    torch.cuda.synchronize()
    if args.nsys:
        torch.cuda.nvtx.range_pop()

    clk0, temp0 = query_gpu()
    times = []
    for _ in range(args.iters):
        # The i-th NVTX range named case.name is the i-th sample
        if args.nsys:
            torch.cuda.nvtx.range_push(case.name)
        times.append(timed_step(adapter, case))
        if args.nsys:
            torch.cuda.nvtx.range_pop()
    clk1, temp1 = query_gpu()

    adapter.cleanup(case)

    rep, kept = pick_representative(times)
    return {
        "case": case,
        "times": times,
        "rep": rep,
        "kept": kept,
        "clock": (clk0, clk1),
        "temp": (temp0, temp1),
    }


def run_generation(adapter: Adapter, g: GenCase, nvtx: bool) -> list[float]:
    """
    One full generation. Return per-step ms, step 0 being the prefill.
    NVTX: <name> around the whole generation, <name>_prefill and <name>_decode
    around each step, so the k-th decode step is <name>_decode/k.
    """
    adapter.gen_prepare(g)
    if nvtx:
        torch.cuda.nvtx.range_push(g.name)
    times = []
    for i in range(g.gen_len + 1):
        if nvtx:
            torch.cuda.nvtx.range_push(f"{g.name}_prefill" if i == 0 else f"{g.name}_decode")
        times.append(timed(lambda: adapter.gen_step(g, i)))
        if nvtx:
            torch.cuda.nvtx.range_pop()
    if nvtx:
        torch.cuda.nvtx.range_pop()
    adapter.gen_cleanup(g)
    return times


def measure_gen(adapter: Adapter, g: GenCase, args) -> dict:
    """Timed runs of one GenCase (warmup is done by the caller). Under nsys only one run is made."""
    n = 1 if args.nsys else args.iters
    clk0, temp0 = query_gpu()
    runs = [run_generation(adapter, g, args.nsys) for _ in range(n)]
    clk1, temp1 = query_gpu()
    if n == 1:
        rep, kept = 0, [0]
    else:
        rep, kept = pick_representative([sum(r) for r in runs])
    return {
        "gen": g,
        "runs": runs,
        "rep": rep,
        "kept": kept,
        "clock": (clk0, clk1),
        "temp": (temp0, temp1),
    }


def profile_generation(adapter: Adapter, g: GenCase, phases: list[str], ceil: dict) -> dict:
    """
    One extra generation with torch.profiler on the chosen phases.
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


# ============================================================================
# Core: output
# ============================================================================

def output_stem(args) -> str:
    today = datetime.date.today().isoformat()
    base = f"{today}-{args.tag}" + ("-gen" if args.generate is not None else "") + ("-nsys" if args.nsys else "")
    stem, n = os.path.join(args.out_dir, base), 2
    while os.path.exists(stem + ".md"):
        stem, n = os.path.join(args.out_dir, f"{base}-{n}"), n + 1
    return stem


def header_lines(adapter: Adapter, args, method: str) -> list[str]:
    return [
        f"# {args.tag} 性能测量" + ("（nsys 下运行，耗时含跟踪开销，只用来定位样例）" if args.nsys else ""),
        "",
        f"- 时间：{datetime.datetime.now().isoformat(timespec='seconds')}",
        f"- commit：{git_commit()}",
        f"- GPU：{torch.cuda.get_device_name()}（物理编号 {physical_gpu()}）",
        f"- 适配器：{type(adapter).__name__}，{json.dumps(adapter.describe(), ensure_ascii=False)}",
        f"- {method}",
        f"- 命令：`{' '.join(shlex.quote(a) for a in sys.argv)}`",
        "",
    ]


def write_results(results: list[dict], skipped: list[tuple[Case, str]], adapter: Adapter, args) -> str:
    os.makedirs(args.out_dir, exist_ok=True)
    stem = output_stem(args)

    with open(stem + ".csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["case", "iter", "ms", "kept", "representative"])
        for r in results:
            for i, t in enumerate(r["times"]):
                w.writerow([r["case"].name, i, f"{t:.4f}", int(i in r["kept"]), int(i == r["rep"])])

    lines = header_lines(adapter, args, f"warmup {args.warmup} 次，测量 {args.iters} 次；IQR 剔除极端值后取离中位数最近的一次")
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

    if args.nsys:
        lines += ["## 查看代表样例", "", "```bash"]
        for r in results:
            lines.append(
                f"nsys stats --report cuda_gpu_kern_sum,nvtx_gpu_proj_sum "
                f"--filter-nvtx {r['case'].name}/{r['rep']} <report>.nsys-rep"
            )
        lines += ["```", ""]

    if skipped:
        lines += ["## 跳过", ""] + [f"- {c.name}：{why}" for c, why in skipped] + [""]

    with open(stem + ".md", "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    return stem


def write_gen_results(results: list[dict], skipped: list[tuple[GenCase, str]], adapter: Adapter, args) -> str:
    os.makedirs(args.out_dir, exist_ok=True)
    stem = output_stem(args)

    with open(stem + ".csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["gen", "run", "step", "phase", "ctx", "ms", "kept", "representative"])
        for r in results:
            g = r["gen"]
            for k, run in enumerate(r["runs"]):
                for i, t in enumerate(run):
                    w.writerow([g.name, k, i, "prefill" if i == 0 else "decode", g.prompt_len + i,
                                f"{t:.4f}", int(k in r["kept"]), int(k == r["rep"])])

    if args.nsys:
        method = f"warmup {args.warmup} 次完整生成，之后只录一次完整生成"
    else:
        method = f"warmup {args.warmup} 次完整生成，测量 {args.iters} 次；按整次总耗时做 IQR 剔除，取离中位数最近的一次"
    lines = header_lines(adapter, args, method)
    lines += [
        "decode 第 i 步（从 1 数）时序列长度为 L+i。tokens/s 按 batch × 步数 / 该阶段耗时计算。",
        "",
        "| 配置 | 样例 # | 总耗时 ms | prefill ms | decode 合计 ms | decode 每步 ms 中位数 | decode 首步/末步 ms | decode tokens/s | 保留/总数 | 总耗时保留范围 ms | SM MHz 起/止 | 温度 °C 起/止 |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in results:
        g, run = r["gen"], r["runs"][r["rep"]]
        dec = run[1:]
        totals = [sum(x) for x in r["runs"]]
        kept_t = [totals[k] for k in r["kept"]]
        dec_cols = (f"{sum(dec):.1f} | {statistics.median(dec):.3f} | {dec[0]:.3f}/{dec[-1]:.3f} "
                    f"| {g.batch * len(dec) / sum(dec) * 1e3:,.0f}") if dec else "- | - | - | -"
        lines.append(
            f"| {g.name} | {r['rep']} | {sum(run):.1f} | {run[0]:.3f} | {dec_cols} "
            f"| {len(kept_t)}/{len(totals)} | {min(kept_t):.1f}–{max(kept_t):.1f} "
            f"| {r['clock'][0]}/{r['clock'][1]} | {r['temp'][0]}/{r['temp'][1]} |"
        )
    lines.append("")

    if args.nsys:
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

    if skipped:
        lines += ["## 跳过", ""] + [f"- {g.name}：{why}" for g, why in skipped] + [""]

    with open(stem + ".md", "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    return stem


def report_json(r: dict, adapter: Adapter, args, hw: dict) -> dict:
    """One GenCase's profiled run as the per-model JSON the viz page reads"""
    g, run = r["gen"], r["runs"][r["rep"]]
    return {
        "model": args.tag,
        "date": datetime.datetime.now().isoformat(timespec="seconds"),
        "commit": git_commit(),
        "command": " ".join(shlex.quote(a) for a in sys.argv),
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
    bench/results/<tag>.latest.json: overwritten every run (not in git).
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
        path = os.path.join(REPO_ROOT, "bench", "baseline", f"{args.tag}.json")
        if os.path.exists(path) and not args.overwrite_baseline:
            print(f"Baseline exists, not overwritten: {path} (use --overwrite-baseline)")
        else:
            paths.append(path)
    for path in paths:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(rep, f, indent=1, ensure_ascii=False)
    return paths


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
# Main
# ============================================================================

def int_list(s: str) -> list[int]:
    return [int(x) for x in s.split(",") if x]


def parse_args():
    p = argparse.ArgumentParser(description="Single-GPU prefill / decode benchmark (see docs/plan/perf_measurement.md)")
    p.add_argument("--model-path", required=True)
    p.add_argument("--model-type", default=None, help="adapter key; defaults to model_type in config.json")
    p.add_argument("--tag", default=None, help="name used in result files; defaults to the model directory name")

    p.add_argument("--prefill-bs", type=int, default=1)
    p.add_argument("--prefill-lens", type=int_list, default=[128, 512, 1024, 2048])
    p.add_argument("--decode-ctx", type=int_list, default=[512, 2048])
    p.add_argument("--decode-bs", type=int_list, default=[1, 4, 16, 64, 128])
    p.add_argument("--warmup", type=int, default=None, help="per case; default 5 (sweep) / 2 full generations (generate)")
    p.add_argument("--iters", type=int, default=None, help="per case; default 30 (sweep) / 10 full generations (generate)")
    p.add_argument("--generate", nargs="*", default=None, metavar="SPEC",
                   help=f"generate mode instead of the sweep; SPEC is L,T,B (prompt len, decode steps, batch) "
                        f"or a preset {list(GEN_PRESETS)}; bare --generate runs 'base' {GEN_PRESETS['base']}")
    p.add_argument("--gpu-mem", type=float, default=0.5, help="gpu_mem_utilization")

    p.add_argument("--torch-prof", nargs="+", choices=["prefill", "decode"], default=None,
                   help="with --generate: after timing, run one more generation under torch.profiler "
                        "and add per-kernel tables for the chosen phases")
    p.add_argument("--save-baseline", action="store_true",
                   help="with --torch-prof: also write bench/baseline/<tag>.json (kept in git) if it does not exist")
    p.add_argument("--overwrite-baseline", action="store_true", help="allow --save-baseline to replace an existing baseline")
    p.add_argument("--nsys", action="store_true", help="add NVTX ranges and cudaProfilerStart/Stop; run under nsys -c cudaProfilerApi")
    p.add_argument("--out-dir", default=os.path.join(REPO_ROOT, "bench", "results"))
    args = p.parse_args()

    args.model_path = os.path.abspath(args.model_path)
    args.tag = args.tag or os.path.basename(os.path.normpath(args.model_path))
    gen = args.generate is not None
    if args.warmup is None:
        args.warmup = 2 if gen else 5
    if args.iters is None:
        args.iters = 10 if gen else 30
    if args.torch_prof and not gen:
        p.error("--torch-prof needs --generate")
    if args.save_baseline and not args.torch_prof:
        p.error("--save-baseline needs --torch-prof")
    if args.torch_prof and args.nsys:
        p.error("--torch-prof and --nsys both use CUPTI; run them separately")
    if args.iters < 4 and not (gen and args.nsys):
        p.error("--iters must be >= 4 to compute quartiles")
    return args


def main():
    args = parse_args()

    try:
        cls = adapter_class(args.model_path, args.model_type)
    except KeyError as e:
        sys.exit(e.args[0])
    adapter = cls(args.model_path, RuntimeArgs(gpu_mem=args.gpu_mem))

    if args.generate is not None:
        main_generate(adapter, args)
    else:
        main_sweep(adapter, args)


def main_sweep(adapter: Adapter, args):
    skipped = []
    def keep_runnable(cases):
        ok = []
        for c in cases:
            why = adapter.check(c)
            if why:
                skipped.append((c, why))
            else:
                ok.append(c)
        return ok

    cases = keep_runnable(sweep_cases(args.prefill_bs, args.prefill_lens, args.decode_ctx, args.decode_bs))
    if not cases:
        sys.exit("No runnable cases")
    adapter.load(cases)
    cases = keep_runnable(cases)

    # Run every case once before profiling starts, so Triton JIT and cuBLAS
    # heuristics are done and nsys only records the warmed-up part
    for c in cases:
        adapter.prepare(c)
        adapter.step(c)
        adapter.cleanup(c)
    torch.cuda.synchronize()

    if args.nsys:
        torch.cuda.profiler.start()
    results = []
    for c in cases:
        r = run_case(adapter, c, args)
        results.append(r)
        print(f"{c.name:24s} rep #{r['rep']:<3d} {r['times'][r['rep']]:9.3f} ms  kept {len(r['kept'])}/{args.iters}  SM {r['clock'][0]}/{r['clock'][1]} MHz")
    if args.nsys:
        torch.cuda.profiler.stop()

    for c, why in skipped:
        print(f"{c.name:24s} skipped: {why}")
    stem = write_results(results, skipped, adapter, args)
    print(f"Results: {stem}.md, {stem}.csv")


def main_generate(adapter: Adapter, args):
    skipped = []
    def keep_runnable(gs):
        ok = []
        for g in gs:
            why = next((w for w in map(adapter.check, g.sizing_cases()) if w), None)
            if why:
                skipped.append((g, why))
            else:
                ok.append(g)
        return ok

    try:
        gens = [parse_gen_spec(s) for s in args.generate or ["base"]]
    except ValueError as e:
        sys.exit(f"--generate: {e}")
    gens = keep_runnable(gens)
    if not gens:
        sys.exit("No runnable generations")
    adapter.load([c for g in gens for c in g.sizing_cases()])
    gens = keep_runnable(gens)

    # Warm up every spec with full generations before profiling starts,
    # so every decode length has been seen and nsys only records warmed-up runs
    for g in gens:
        for _ in range(args.warmup):
            run_generation(adapter, g, nvtx=False)
    torch.cuda.synchronize()

    if args.nsys:
        torch.cuda.profiler.start()
    results = []
    for g in gens:
        r = measure_gen(adapter, g, args)
        results.append(r)
        run = r["runs"][r["rep"]]
        dec = run[1:]
        dec_str = f"decode median {statistics.median(dec):.3f} ms/step" if dec else "no decode"
        print(f"{g.name:24s} rep #{r['rep']:<3d} total {sum(run):9.1f} ms  prefill {run[0]:8.3f} ms  {dec_str}  "
              f"kept {len(r['kept'])}/{len(r['runs'])}  SM {r['clock'][0]}/{r['clock'][1]} MHz")
    if args.nsys:
        torch.cuda.profiler.stop()

    # After all timing, so the profiler never overlaps the timed runs
    json_paths = []
    if args.torch_prof:
        hw = hardware_info()
        for r in results:
            r["prof"] = profile_generation(adapter, r["gen"], args.torch_prof, hw["ceilings"])
            for phase, t in r["prof"].items():
                o = t["ops"]
                print(f"{r['gen'].name:24s} torch.profiler {phase}: {len(t['kernels'])} kernels, "
                      f"{sum(x['us'] for x in t['kernels']) / 1e3:.3f} ms GPU busy" + (" per step" if phase == "decode" else "") +
                      f"; ops aligned in {o['aligned_steps']}/{o['steps']} steps" + (f", missing {o['missing']}" if o["missing"] else ""))
        json_paths = write_json(results, adapter, args, hw)

    for g, why in skipped:
        print(f"{g.name:24s} skipped: {why}")
    stem = write_gen_results(results, skipped, adapter, args)
    print(f"Results: {stem}.md, {stem}.csv" + (f", {stem}-kernels.csv" if args.torch_prof else ""))
    for p in json_paths:
        print(f"JSON: {p}")


def hardware_info() -> dict:
    """Datasheet spec of this GPU model plus ceilings measured on this card, if any"""
    name = torch.cuda.get_device_name()
    spec = GPUS.get(name)
    if spec is None:
        sys.exit(f"No datasheet entry for '{name}' in runspec/hardware/gpus.py")
    measured = load_measured(physical_gpu())
    if measured is None:
        print(f"No measured ceilings ({measured_path(physical_gpu())}); theory uses the datasheet only. "
              f"Run runspec/hardware/measure.py to add them.")
    return {
        "spec": dataclasses.asdict(spec),
        "measured": measured,
        "ceilings": ceilings(spec, measured),
    }


if __name__ == "__main__":
    main()
