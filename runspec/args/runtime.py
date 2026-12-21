"""Runtime: how the engine runs, independent of the workload"""

import dataclasses

# What swiftLLM supports today; widen these as the engine gains features
SUPPORTED_DTYPES = ("fp16",)
SUPPORTED_KV_DTYPES = ("fp16",)


@dataclasses.dataclass(frozen=True)
class RuntimeArgs:
    dtype: str = "fp16"         # weights and activations
    kv_dtype: str = "fp16"      # KV cache
    block_size: int = 16        # tokens per KV block
    gpu_mem: float = 0.5        # gpu_mem_utilization; the server is shared, so not 0.99

    def __post_init__(self):
        if self.dtype not in SUPPORTED_DTYPES:
            raise ValueError(f"dtype {self.dtype} not supported yet, only {SUPPORTED_DTYPES}")
        if self.kv_dtype not in SUPPORTED_KV_DTYPES:
            raise ValueError(f"kv_dtype {self.kv_dtype} not supported yet, only {SUPPORTED_KV_DTYPES}")

    def blocks_for(self, length: int) -> int:
        return (length + self.block_size - 1) // self.block_size


DTYPE_BYTES = {"fp16": 2, "bf16": 2, "fp32": 4, "fp8": 1, "int8": 1, "int4": 0.5}
