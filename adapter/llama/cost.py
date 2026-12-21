"""
Per-op FLOPs and bytes of one swiftLLM Llama forward, in launch order
(swiftllm/worker/model.py, layers/*.py). Bytes are the minimum traffic of an
ideal kernel: each input read once, each output written once.
"""

import dataclasses

from adapter.ops import Op, gemm
from runspec.args import DTYPE_BYTES, RuntimeArgs

TENSOR = {"fp16": "tensor_fp16_fp32acc", "bf16": "tensor_bf16_fp32acc"}


def llama_ops(cfg, rt: RuntimeArgs, phase: str, lengths: list[int]) -> list[Op]:
    """
    phase "prefill": lengths are the prompt lengths, every token is processed.
    phase "decode":  lengths are the context lengths including this step's token, one token per sequence.
    """
    s, kvs = DTYPE_BYTES[rt.dtype], DTYPE_BYTES[rt.kv_dtype]
    tc = TENSOR[rt.dtype]
    h, d, nq, nkv, f, V = cfg.hidden_size, cfg.head_dim, cfg.num_q_heads, cfg.num_kv_heads, cfg.ffn_inter_dim, cfg.vocab_size
    kvd = nkv * d
    B = len(lengths)
    N = sum(lengths) if phase == "prefill" else B          # tokens in this forward

    if phase == "prefill":
        # Causal: token i attends to i+1 keys; QK^T and PV are 2*d FLOPs per (query, key) pair each
        pairs = sum(l * (l + 1) // 2 for l in lengths)
        attn = Op("attention", "attn", tc, 4 * d * nq * pairs, s * (2 * N * h + 2 * N * kvd),
                  (r"flash_fwd",), extra=r"Memcpy DtoD|direct_copy")
        kv_store_kernel = r"kvcache_mgmt_prefill"
    else:
        ctx = sum(lengths)
        attn = Op("attention", "attn", tc, 4 * d * nq * ctx, kvs * 2 * kvd * ctx + s * 2 * B * h,
                  (r"paged_attention_phase1", r"paged_attention_phase2"))
        kv_store_kernel = r"kvcache_mgmt_decoding"

    ops = [Op("embed", "embed", None, 0, s * 2 * N * h, (r"indexSelect|gather",), before_next=True)]
    for i in range(cfg.num_layers):
        ops += [
            # x += residual; residual = x; x = rmsnorm(x): read 2, write 2
            Op("attn_norm", "norm", "cuda_fp32", 4 * N * h, s * (4 * N * h + h), (r"fused_add_rmsnorm",), layer=i),
            gemm("q_proj", "attn", N, h, h, s, tc, i),
            gemm("k_proj", "attn", N, h, kvd, s, tc, i),
            gemm("v_proj", "attn", N, h, kvd, s, tc, i),
            # rotate q and k in place; cos / sin read per token
            Op("rope", "rope", "cuda_fp32", 3 * N * (h + kvd), s * (2 * N * (h + kvd) + N * d), (r"rotary",), layer=i),
            Op("kv_store", "attn", None, 0, s * 2 * N * kvd + kvs * 2 * N * kvd, (kv_store_kernel,), layer=i),
            dataclasses.replace(attn, layer=i),
            gemm("o_proj", "attn", N, h, h, s, tc, i),
            Op("ffn_norm", "norm", "cuda_fp32", 4 * N * h, s * (4 * N * h + h), (r"fused_add_rmsnorm",), layer=i),
            gemm("up_gate_proj", "mlp", N, h, 2 * f, s, tc, i),
            # silu(gate) * up, written in place into the first half: read 2f, write f
            Op("silu_and_mul", "mlp", "cuda_fp32", 5 * N * f, s * 3 * N * f, (r"silu_and_mul",), layer=i),
            gemm("down_proj", "mlp", N, f, h, s, tc, i),
        ]
    ops += [
        Op("residual_add", "norm", "cuda_fp32", N * h, s * 3 * N * h, (r"CUDAFunctor_add<c10::Half",)),
        Op("final_norm", "norm", "cuda_fp32", 4 * B * h, s * (2 * B * h + h), (r"_fwd_rmsnorm",)),
        gemm("lm_head", "lmhead", B, h, V, s, tc),
        Op("argmax", "lmhead", None, 0, s * B * V, (r"ArgMax",)),
    ]
    return ops

