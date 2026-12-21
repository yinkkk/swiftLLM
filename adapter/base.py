"""Adapter interface: one subclass per model family, registered in adapter/__init__.py"""

from adapter.cases import Case, GenCase


class Adapter:
    """
    The interface between a model family and the scripts that drive it
    (bench/perf.py and others). The scripts only call these methods.

    Call order:
        __init__(model_path, gpu_mem)  read the model config only, no GPU memory yet
        check(case)                    filter by static limits (e.g. max position)
        load(cases)                    load weights and allocate KV cache for the runnable cases
        check(case)                    filter again by runtime limits (e.g. number of KV blocks)
        sweep:    for each case: prepare -> step x N -> cleanup
        generate: for each run:  gen_prepare -> gen_step(0..T) -> gen_cleanup

    In generate mode, load() and check() receive GenCase.sizing_cases().
    """

    def __init__(self, model_path: str, gpu_mem: float = 0.5):
        self.model_path = model_path
        self.gpu_mem = gpu_mem      # gpu_mem_utilization

    def describe(self) -> dict:
        """Extra info for result headers, e.g. dtype"""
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

    def gen_prepare(self, g: GenCase):
        """Build the prompts for one generation (not timed)"""
        raise NotImplementedError

    def gen_step(self, g: GenCase, i: int):
        """Step 0 is the prefill; step i >= 1 decodes the token sampled by step i-1 (timed)"""
        raise NotImplementedError

    def gen_cleanup(self, g: GenCase):
        """Release the sequences of the generation (not timed)"""
        raise NotImplementedError
