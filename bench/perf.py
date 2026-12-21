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

Usage:
    CUDA_VISIBLE_DEVICES=2 /data/yqj/envs/engine/bin/python bench/perf.py \
        --model-path models/TinyLlama-1.1B-Chat-v1.0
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
        for each case: prepare -> step x N -> cleanup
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


def timed_step(adapter: Adapter, case: Case) -> float:
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    adapter.step(case)
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) * 1e3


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
    base = f"{today}-{args.tag}" + ("-nsys" if args.nsys else "")
    stem, n = os.path.join(args.out_dir, base), 2
    while os.path.exists(stem + ".md"):
        stem, n = os.path.join(args.out_dir, f"{base}-{n}"), n + 1
    return stem


def write_results(results: list[dict], skipped: list[tuple[Case, str]], adapter: Adapter, args) -> str:
    os.makedirs(args.out_dir, exist_ok=True)
    stem = output_stem(args)

    with open(stem + ".csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["case", "iter", "ms", "kept", "representative"])
        for r in results:
            for i, t in enumerate(r["times"]):
                w.writerow([r["case"].name, i, f"{t:.4f}", int(i in r["kept"]), int(i == r["rep"])])

    lines = [
        f"# {args.tag} 性能测量" + ("（nsys 下运行，耗时含跟踪开销，只用来定位样例）" if args.nsys else ""),
        "",
        f"- 时间：{datetime.datetime.now().isoformat(timespec='seconds')}",
        f"- commit：{git_commit()}",
        f"- GPU：{torch.cuda.get_device_name()}（物理编号 {physical_gpu()}）",
        f"- 适配器：{type(adapter).__name__}，{json.dumps(adapter.describe(), ensure_ascii=False)}",
        f"- warmup {args.warmup} 次，测量 {args.iters} 次；IQR 剔除极端值后取离中位数最近的一次",
        f"- 命令：`{' '.join(shlex.quote(a) for a in sys.argv)}`",
        "",
    ]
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
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--iters", type=int, default=30)
    p.add_argument("--gpu-mem", type=float, default=0.5, help="gpu_mem_utilization")

    p.add_argument("--nsys", action="store_true", help="add NVTX ranges and cudaProfilerStart/Stop; run under nsys -c cudaProfilerApi")
    p.add_argument("--out-dir", default=os.path.join(REPO_ROOT, "bench", "results"))
    args = p.parse_args()

    args.model_path = os.path.abspath(args.model_path)
    args.tag = args.tag or os.path.basename(os.path.normpath(args.model_path))
    if args.iters < 4:
        p.error("--iters must be >= 4 to compute quartiles")
    return args


def main():
    args = parse_args()

    with open(os.path.join(args.model_path, "config.json"), encoding="utf-8") as f:
        model_type = args.model_type or json.load(f)["model_type"]
    if model_type not in ADAPTERS:
        sys.exit(f"No adapter for model_type '{model_type}'. Available: {list(ADAPTERS)}")
    adapter = ADAPTERS[model_type](args)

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


if __name__ == "__main__":
    main()
