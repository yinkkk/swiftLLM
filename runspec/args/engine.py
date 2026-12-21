"""Build swiftllm.EngineConfig from runspec args, so args stay the single source"""

from runspec.args.runtime import RuntimeArgs
from runspec.args.workload import Case


def engine_config(rt: RuntimeArgs, model_path: str, cases: list[Case]):
    """EngineConfig sized for exactly these cases (no CPU swap space)"""
    import swiftllm
    max_len = max(c.length for c in cases)
    max_batch = max(c.batch for c in cases)
    return swiftllm.EngineConfig(
        model_path = model_path,
        use_dummy = False,

        block_size = rt.block_size,
        gpu_mem_utilization = rt.gpu_mem,
        num_cpu_blocks = 0,
        max_seqs_in_block_table = max_batch,
        max_blocks_per_seq = rt.blocks_for(max_len),

        # profile_num_blocks() forges a prefill batch of this size to measure peak memory
        max_batch_size = max_batch,
        max_tokens_in_batch = max(c.num_tokens for c in cases),
    )
