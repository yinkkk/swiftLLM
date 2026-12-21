"""
Single-GPU prefill / decode benchmark. The measurement method is described in
docs/plan/perf_measurement.md.

The script has two parts:
- Core (model independent): build cases, warmup, time, drop outliers, pick a
  representative sample, NVTX ranges for nsys, write results.
- Adapters (one per model family): load the model, tell whether a case can
  run, run one prefill / decode step, clean up.

To support a new model family, subclass `Adapter` and register it in `ADAPTERS`.
The core should not need to change.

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
import subprocess
import sys
import time

import torch

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


# ============================================================================
# Cases
# ============================================================================

@dataclasses.dataclass(frozen=True)
class Case:
    kind: str       # "prefill" or "decode"
    batch: int
    length: int     # prefill: prompt length; decode: context length, including the token of this step

    @property
    def name(self) -> str:
        if self.kind == "prefill":
            return f"prefill_bs{self.batch}_L{self.length}"
        return f"decode_bs{self.batch}_ctx{self.length}"

    @property
    def num_tokens(self) -> int:
        """Number of tokens processed by one forward"""
        return self.batch * self.length if self.kind == "prefill" else self.batch


def build_cases(args) -> list[Case]:
    cases = [Case("prefill", args.prefill_bs, l) for l in args.prefill_lens]
    cases += [Case("decode", bs, ctx) for ctx in args.decode_ctx for bs in args.decode_bs]
    return cases


@dataclasses.dataclass(frozen=True)
class GenCase:
    """One real generation: prefill prompt_len tokens, then gen_len decode steps"""
    prompt_len: int
    gen_len: int    # number of decode steps; the prefill already samples one token, so gen_len + 1 new tokens
    batch: int

    @property
    def name(self) -> str:
        return f"gen_L{self.prompt_len}_T{self.gen_len}_bs{self.batch}"

    def sizing_cases(self) -> list[Case]:
        """The largest prefill and decode steps of this generation, used to size and check the model"""
        return [Case("prefill", self.batch, self.prompt_len),
                Case("decode", self.batch, self.prompt_len + self.gen_len)]


# Common generation shapes: (prompt_len, gen_len, batch). Pass L,T,B to --generate for anything else.
GEN_PRESETS = {
    "base":    (1024, 256, 1),
    "chat":    (128, 512, 1),     # short prompt, long answer: decode dominates
    "rag":     (1536, 128, 1),    # long prompt, short answer: prefill weighs more
    "batch16": (1024, 256, 16),   # batched decode
}


def build_gen_cases(args) -> list[GenCase]:
    gens = []
    for spec in args.generate or ["base"]:
        if spec in GEN_PRESETS:
            gens.append(GenCase(*GEN_PRESETS[spec]))
            continue
        v = int_list(spec)
        if len(v) != 3:
            sys.exit(f"--generate: '{spec}' is neither a preset {list(GEN_PRESETS)} nor L,T,B")
        gens.append(GenCase(*v))
    return gens


# ============================================================================
# Adapters: the replaceable part, one per model family
# ============================================================================

class Adapter:
    """
    The interface between the core and a model. The core only calls these methods.

    Call order:
        __init__(args)        read the model config only, no GPU memory yet
        check(case)           filter by static limits (e.g. max position)
        load(cases)           load weights and allocate KV cache for the runnable cases
        check(case)           filter again by runtime limits (e.g. number of KV blocks)
        sweep:    for each case: prepare -> step x N -> cleanup
        generate: for each run:  gen_prepare -> gen_step(0..T) -> gen_cleanup

    In generate mode, load() and check() receive GenCase.sizing_cases().
    """

    def __init__(self, args):
        self.args = args

    def describe(self) -> dict:
        """Extra info written to the result header, e.g. dtype"""
        return {}

    def check(self, case: Case) -> str | None:
        """Return the reason if the case cannot run, else None"""
        return None

    def load(self, cases: list[Case]):
        raise NotImplementedError

    def prepare(self, case: Case):
        """Build inputs for the case (not timed)"""
        raise NotImplementedError

    def step(self, case: Case):
        """Run one forward (this is what gets timed)"""
        raise NotImplementedError

    def cleanup(self, case: Case):
        """Release resources taken by the case (not timed)"""
        raise NotImplementedError

    def gen_prepare(self, g: GenCase):
        """Build the prompts for one generation (not timed)"""
        raise NotImplementedError

    def gen_step(self, g: GenCase, i: int):
        """Step 0 is the prefill; step i >= 1 decodes the token sampled by step i-1 (timed)"""
        raise NotImplementedError

    def gen_cleanup(self, g: GenCase):
        """Release the sequences of the generation (not timed)"""
        raise NotImplementedError


class LlamaAdapter(Adapter):
    BLOCK_SIZE = 16

    def __init__(self, args):
        super().__init__(args)
        from swiftllm.model_config import LlamaModelConfig
        self.model_config = LlamaModelConfig.load_from_model_path(args.model_path)
        self.model = None
        self.num_blocks = None

    def describe(self) -> dict:
        return {
            "dtype": "fp16",
            "block_size": self.BLOCK_SIZE,
            "num_gpu_blocks": self.num_blocks,
        }

    def _blocks_needed(self, case: Case) -> int:
        return case.batch * ((case.length + self.BLOCK_SIZE - 1) // self.BLOCK_SIZE)

    def check(self, case: Case) -> str | None:
        max_pos = self.model_config.max_position_embeddings
        if case.length > max_pos:
            return f"length {case.length} > max_position_embeddings {max_pos}"
        if self.num_blocks is not None and self._blocks_needed(case) > self.num_blocks:
            return f"needs {self._blocks_needed(case)} KV blocks, only {self.num_blocks} available"
        return None

    def load(self, cases: list[Case]):
        import swiftllm
        max_len = max(c.length for c in cases)
        max_batch = max(c.batch for c in cases)
        engine_config = swiftllm.EngineConfig(
            model_path = self.args.model_path,
            use_dummy = False,

            block_size = self.BLOCK_SIZE,
            gpu_mem_utilization = self.args.gpu_mem,
            num_cpu_blocks = 0,
            max_seqs_in_block_table = max_batch,
            max_blocks_per_seq = (max_len + self.BLOCK_SIZE - 1) // self.BLOCK_SIZE,

            # profile_num_blocks() forges a prefill batch of this size to measure peak memory
            max_batch_size = max_batch,
            max_tokens_in_batch = max(c.num_tokens for c in cases),
        )
        self.model = swiftllm.LlamaModel(engine_config)
        self.model.load_weights()
        self.num_blocks = self.model.profile_num_blocks()
        self.model.init_kvcache_and_swap(self.num_blocks)

    def prepare(self, case: Case):
        # Token values do not affect timing; use a fixed seed so runs are reproducible
        gen = torch.Generator().manual_seed(0)
        self.seq_ids = list(range(case.batch))
        if case.kind == "prefill":
            self.input_ids = torch.randint(0, self.model_config.vocab_size, (case.batch, case.length), generator=gen).tolist()
            self.decoding_seq_lens = []
        else:
            # No real prefill needed: forward() allocates blocks for `length` tokens.
            # The KV content is garbage, but the amount read and written is the same.
            self.input_ids = torch.randint(0, self.model_config.vocab_size, (case.batch, 1), generator=gen).tolist()
            self.decoding_seq_lens = [case.length] * case.batch

    def step(self, case: Case):
        self.model.forward(self.input_ids, self.seq_ids, self.decoding_seq_lens)

    def cleanup(self, case: Case):
        self.model.free_seqs_resources(self.seq_ids)

    def gen_prepare(self, g: GenCase):
        gen = torch.Generator().manual_seed(0)
        self.seq_ids = list(range(g.batch))
        self.prompt_ids = torch.randint(0, self.model_config.vocab_size, (g.batch, g.prompt_len), generator=gen).tolist()
        self.last_tokens = None

    def gen_step(self, g: GenCase, i: int):
        if i == 0:
            self.last_tokens = self.model.forward(self.prompt_ids, self.seq_ids, [])
        else:
            # Step i feeds the token at position prompt_len + i - 1, so the sequence holds prompt_len + i tokens
            self.last_tokens = self.model.forward(
                [[t] for t in self.last_tokens], self.seq_ids, [g.prompt_len + i] * g.batch)

    def gen_cleanup(self, g: GenCase):
        self.model.free_seqs_resources(self.seq_ids)


# model_type in config.json -> adapter
ADAPTERS: dict[str, type[Adapter]] = {
    "llama": LlamaAdapter,
}


# ============================================================================
# Core: timing and representative sample
# ============================================================================

def physical_gpu() -> str:
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    return visible.split(",")[0].strip() if visible else "0"


def query_gpu() -> tuple[str, str]:
    """(SM MHz, temperature C) of the GPU in use"""
    out = subprocess.run(
        ["nvidia-smi", "-i", physical_gpu(), "--query-gpu=clocks.sm,temperature.gpu", "--format=csv,noheader,nounits"],
        capture_output=True, text=True, check=False,
    ).stdout.strip()
    parts = [p.strip() for p in out.split(",")]
    return (parts[0], parts[1]) if len(parts) == 2 else ("?", "?")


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


# ============================================================================
# Core: output
# ============================================================================

def git_commit() -> str:
    def git(*a):
        return subprocess.run(["git", "-C", REPO_ROOT, *a], capture_output=True, text=True, check=False).stdout.strip()
    commit = git("rev-parse", "--short", "HEAD")
    return commit + ("+dirty" if git("status", "--porcelain", "--untracked-files=no") else "")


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

    if skipped:
        lines += ["## 跳过", ""] + [f"- {g.name}：{why}" for g, why in skipped] + [""]

    with open(stem + ".md", "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    return stem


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
    if args.iters < 4 and not (gen and args.nsys):
        p.error("--iters must be >= 4 to compute quartiles")
    return args


def main():
    args = parse_args()

    with open(os.path.join(args.model_path, "config.json"), encoding="utf-8") as f:
        model_type = args.model_type or json.load(f)["model_type"]
    if model_type not in ADAPTERS:
        sys.exit(f"No adapter for model_type '{model_type}'. Available: {list(ADAPTERS)}")
    adapter = ADAPTERS[model_type](args)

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

    cases = keep_runnable(build_cases(args))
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

    gens = keep_runnable(build_gen_cases(args))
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

    for g, why in skipped:
        print(f"{g.name:24s} skipped: {why}")
    stem = write_gen_results(results, skipped, adapter, args)
    print(f"Results: {stem}.md, {stem}.csv")


if __name__ == "__main__":
    main()
