"""
End-to-end check of every decode impl against the eager reference (reference.py).

    CUDA_VISIBLE_DEVICES=2 /data/yqj/envs/engine/bin/python -m pytest megakernel/tests -v

MK_MODEL_PATH overrides the model (default models/TinyLlama-1.1B-Chat-v1.0).
"""

import os

import pytest
import torch

from adapter.runinfo import REPO_ROOT
from megakernel.adapter import IMPLS
from megakernel.tests.reference import generate, load_adapter, ref_path
from runspec.args import parse_gen_spec

MODEL_PATH = os.environ.get("MK_MODEL_PATH", os.path.join(REPO_ROOT, "models", "TinyLlama-1.1B-Chat-v1.0"))
GEN = parse_gen_spec("base")


@pytest.fixture(scope="module")
def ref() -> dict:
    path = ref_path(MODEL_PATH, GEN)
    if not os.path.exists(path):
        pytest.fail(f"No reference at {path}; record it with megakernel/tests/reference.py --model-path {MODEL_PATH}")
    ref = torch.load(path)
    assert ref["gen"] == [GEN.prompt_len, GEN.gen_len, GEN.batch]
    return ref


_adapters = {}


def adapter_for(impl: str):
    """One loaded model per impl for the whole session; loading takes longer than a generation"""
    if impl not in _adapters:
        _adapters[impl] = load_adapter(MODEL_PATH, GEN, impl)
    return _adapters[impl]


def first_mismatch(a: list, b: list) -> str:
    i = next(i for i, (x, y) in enumerate(zip(a, b)) if x != y)
    return f"first differs at step {i} (0 = prefill): got {a[i]}, reference {b[i]}"


@pytest.mark.parametrize("impl", list(IMPLS))
def test_tokens_match_reference(impl: str, ref: dict):
    # Exact match: up to v0 every impl replays the same kernels as eager, so the tokens
    # must be identical. From v1 (own kernels) this stays the bar for tokens; the logits
    # tolerance is a separate decision (docs/plan/megakernel.md, v1 step 4).
    adapter = adapter_for(impl)
    tokens, _ = generate(adapter, GEN, with_logits=False)
    assert adapter.prompt_ids == ref["prompt_ids"], "gen_prepare built a different prompt than the reference"
    assert len(tokens) == len(ref["tokens"])
    assert tokens == ref["tokens"], first_mismatch(tokens, ref["tokens"])


def test_eager_logits_bitwise(ref: dict):
    # The reference is only a fixed target if eager itself is deterministic across
    # processes: same GPU model, same kernels, same inputs -> identical fp16 logits.
    # No tolerance on purpose; if this fails, find the nondeterministic kernel first.
    _, logits = generate(adapter_for("eager"), GEN, with_logits=True)
    assert logits.shape == ref["logits"].shape
    diff = (logits.float() - ref["logits"].float()).abs()
    assert torch.equal(logits, ref["logits"]), \
        f"max |diff| {diff.max().item():.3e} at {tuple(torch.nonzero(diff == diff.max())[0].tolist())}"
