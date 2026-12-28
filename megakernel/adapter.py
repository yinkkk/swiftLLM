"""MegaLlamaAdapter: LlamaAdapter whose decode steps go through a chosen implementation"""

from adapter.llama import LlamaAdapter
from runspec.args import GenCase, RuntimeArgs


def _eager(model):
    return model.forward


# impl name -> factory(model) -> decode function.
#
# The factory is called once in load(), after the weights and the KV cache are ready.
# The decode function has the decode-only signature of LlamaModel.forward:
#     decode(input_ids_list, seq_ids_list, decoding_seq_lens_list) -> list[int]
# input_ids_list is [[token]] per sequence; the return value is the next token per sequence,
# already on the CPU (the eager path does .tolist() every step, so every impl must too).
IMPLS = {
    "eager": _eager,
}


class MegaLlamaAdapter(LlamaAdapter):
    def __init__(self, model_path: str, rt: RuntimeArgs, impl: str = "eager"):
        super().__init__(model_path, rt)
        if impl not in IMPLS:
            raise ValueError(f"Unknown impl '{impl}'. Available: {list(IMPLS)}")
        self.impl = impl
        self.decode = None

    def describe(self) -> dict:
        return {**super().describe(), "impl": self.impl}

    def load(self, cases):
        super().load(cases)
        self.decode = IMPLS[self.impl](self.model)

    def gen_step(self, g: GenCase, i: int):
        # Same as LlamaAdapter.gen_step, except that decode steps call self.decode
        if i == 0:
            self.last_tokens = self.model.forward(self.prompt_ids, self.seq_ids, [])
        else:
            self.last_tokens = self.decode(
                [[t] for t in self.last_tokens], self.seq_ids, [g.prompt_len + i] * g.batch)
