"""
Inference arguments, the single source for every script.

    workload.py   Case / GenCase / presets: what is run
    runtime.py    RuntimeArgs: dtype, KV dtype, block size, memory share
    engine.py     RuntimeArgs + cases -> swiftllm.EngineConfig
    cli.py        command-line flags for the above
"""

from runspec.args.runtime import DTYPE_BYTES, RuntimeArgs
from runspec.args.workload import GEN_PRESETS, Case, GenCase, parse_gen_spec, sweep_cases
