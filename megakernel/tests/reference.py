"""
The eager reference every decode impl is checked against: the greedy tokens of one
generation and the logits of every step, from swiftLLM's own eager path.

Record it once per GPU setup (overwrites the file):
    CUDA_VISIBLE_DEVICES=2 /data/yqj/envs/engine/bin/python megakernel/tests/reference.py \
        --model-path models/TinyLlama-1.1B-Chat-v1.0          # 1024,256,1
"""

import argparse
import contextlib
import datetime
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))   # repo root

import torch

from adapter.runinfo import REPO_ROOT, git_commit, physical_gpu
from megakernel.adapter import MegaLlamaAdapter
from runspec.args import GenCase, RuntimeArgs, parse_gen_spec

REF_DIR = os.path.join(REPO_ROOT, "megakernel", "tests", "ref")     # not in git: ~16 MB of logits per file


def ref_path(model_path: str, g: GenCase) -> str:
    return os.path.join(REF_DIR, f"{os.path.basename(os.path.normpath(model_path))}-{g.name}.pt")


@contextlib.contextmanager
def tap_logits(out: list):
    """
    Append a CPU copy of the logits of every eager forward to out.
    The logits are the output of the `linear` call inside LlamaPostLayer.forward, so wrap
    that module-level name; nothing else in post_layer calls it.
    """
    from swiftllm.worker.layers import post_layer
    orig = post_layer.linear

    def linear(a, w):
        y = orig(a, w)
        out.append(y.cpu())
        return y

    post_layer.linear = linear
    try:
        yield
    finally:
        post_layer.linear = orig


def generate(adapter: MegaLlamaAdapter, g: GenCase, with_logits: bool) -> tuple[list[list[int]], torch.Tensor | None]:
    """
    One generation through adapter.gen_step, same as the timed runs.
    Return the tokens of steps 0..T ([T+1][batch]) and, if with_logits, the logits
    [T+1, batch, vocab] (only the eager impl goes through post_layer every step).
    """
    logits = []
    tokens = []
    adapter.gen_prepare(g)
    with tap_logits(logits) if with_logits else contextlib.nullcontext():
        for i in range(g.gen_len + 1):
            adapter.gen_step(g, i)
            tokens.append(list(adapter.last_tokens))
    adapter.gen_cleanup(g)
    if not with_logits:
        return tokens, None
    assert len(logits) == g.gen_len + 1, f"tapped {len(logits)} logits for {g.gen_len + 1} steps"
    return tokens, torch.stack(logits)


def load_adapter(model_path: str, g: GenCase, impl: str) -> MegaLlamaAdapter:
    adapter = MegaLlamaAdapter(model_path, RuntimeArgs(), impl)
    adapter.load(g.sizing_cases())
    for c in g.sizing_cases():
        why = adapter.check(c)
        if why:
            raise RuntimeError(f"{g.name}: {why}")
    return adapter


def record(model_path: str, g: GenCase) -> str:
    adapter = load_adapter(model_path, g, "eager")
    tokens, logits = generate(adapter, g, with_logits=True)
    # The tapped tensor must be the one the tokens were sampled from
    assert logits.argmax(dim=-1).tolist() == tokens, "argmax of the tapped logits differs from the sampled tokens"
    ref = {
        "gen": [g.prompt_len, g.gen_len, g.batch],
        "prompt_ids": adapter.prompt_ids,
        "tokens": tokens,
        "logits": logits,
        "meta": {
            "date": datetime.datetime.now().isoformat(timespec="seconds"),
            "commit": git_commit(),
            "gpu": f"{torch.cuda.get_device_name()} (physical {physical_gpu()})",
            "torch": str(torch.__version__),   # TorchVersion is not loadable with weights_only=True
        },
    }
    path = ref_path(model_path, g)
    os.makedirs(REF_DIR, exist_ok=True)
    torch.save(ref, path)
    return path


def main():
    p = argparse.ArgumentParser(description="Record the eager reference for the megakernel tests")
    p.add_argument("--model-path", required=True)
    p.add_argument("--generate", default="base", metavar="SPEC", help="L,T,B or a preset name")
    args = p.parse_args()
    path = record(os.path.abspath(args.model_path), parse_gen_spec(args.generate))
    print(f"Reference: {path}")


if __name__ == "__main__":
    main()
