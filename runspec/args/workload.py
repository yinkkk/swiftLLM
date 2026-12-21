"""
Workload: what is run (batch, prompt / context length, decode steps).

- Case: one isolated forward, either a prefill or a decode step.
- GenCase: one real generation, a prefill followed by T decode steps.
"""

import dataclasses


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


def sweep_cases(prefill_bs: int, prefill_lens: list[int], decode_ctx: list[int], decode_bs: list[int]) -> list[Case]:
    """Prefill cases for every length, then decode cases for every (context, batch)"""
    cases = [Case("prefill", prefill_bs, l) for l in prefill_lens]
    cases += [Case("decode", bs, ctx) for ctx in decode_ctx for bs in decode_bs]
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


# Common generation shapes: (prompt_len, gen_len, batch). Anything else can be given as "L,T,B".
GEN_PRESETS = {
    "base":    (1024, 256, 1),
    "chat":    (128, 512, 1),     # short prompt, long answer: decode dominates
    "rag":     (1536, 128, 1),    # long prompt, short answer: prefill weighs more
    "batch16": (1024, 256, 16),   # batched decode
}


def parse_gen_spec(spec: str) -> GenCase:
    """A preset name, or "L,T,B" (prompt length, decode steps, batch)"""
    if spec in GEN_PRESETS:
        return GenCase(*GEN_PRESETS[spec])
    v = [int(x) for x in spec.split(",") if x]
    if len(v) != 3:
        raise ValueError(f"'{spec}' is neither a preset {list(GEN_PRESETS)} nor L,T,B")
    return GenCase(*v)
