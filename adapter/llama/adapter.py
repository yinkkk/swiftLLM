"""Llama family (TinyLlama, Llama-2, ...) on swiftLLM's LlamaModel"""

import torch

from adapter.base import Adapter
from adapter.llama.cost import llama_ops
from adapter.ops import Op
from runspec.args import Case, GenCase, RuntimeArgs
from runspec.args.engine import engine_config


class LlamaAdapter(Adapter):
    def __init__(self, model_path: str, rt: RuntimeArgs):
        super().__init__(model_path, rt)
        from swiftllm.model_config import LlamaModelConfig
        self.model_config = LlamaModelConfig.load_from_model_path(model_path)
        self.model = None
        self.num_blocks = None

    def describe(self) -> dict:
        return {
            "dtype": self.rt.dtype,
            "kv_dtype": self.rt.kv_dtype,
            "block_size": self.rt.block_size,
            "num_gpu_blocks": self.num_blocks,
        }

    def _blocks_needed(self, case: Case) -> int:
        return case.batch * self.rt.blocks_for(case.length)

    def check(self, case: Case) -> str | None:
        max_pos = self.model_config.max_position_embeddings
        if case.length > max_pos:
            return f"length {case.length} > max_position_embeddings {max_pos}"
        if self.num_blocks is not None and self._blocks_needed(case) > self.num_blocks:
            return f"needs {self._blocks_needed(case)} KV blocks, only {self.num_blocks} available"
        return None

    def load(self, cases: list[Case]):
        import swiftllm
        self.model = swiftllm.LlamaModel(engine_config(self.rt, self.model_path, cases))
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

    def ops(self, phase: str, lengths: list[int]) -> list[Op]:
        return llama_ops(self.model_config, self.rt, phase, lengths)
