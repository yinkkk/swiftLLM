"""Llama family (TinyLlama, Llama-2, ...) on swiftLLM's LlamaModel"""

import torch

from adapter.base import Adapter
from adapter.cases import Case, GenCase


class LlamaAdapter(Adapter):
    BLOCK_SIZE = 16

    def __init__(self, model_path: str, gpu_mem: float = 0.5):
        super().__init__(model_path, gpu_mem)
        from swiftllm.model_config import LlamaModelConfig
        self.model_config = LlamaModelConfig.load_from_model_path(model_path)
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
            model_path = self.model_path,
            use_dummy = False,

            block_size = self.BLOCK_SIZE,
            gpu_mem_utilization = self.gpu_mem,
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
