"""
Per-model-family glue between swiftLLM and the scripts that drive it.

    adapter/base.py         Adapter interface
    adapter/<family>/       one folder per model family
    adapter/stats.py        timing and representative-sample selection
    adapter/profiling.py    per-kernel GPU time from torch.profiler
    adapter/runinfo.py      GPU / git info for result headers

Workload and runtime arguments live in runspec/args.

To add a model family: create adapter/<family>/, subclass Adapter, and register it in ADAPTERS.
"""

import json
import os

from adapter.base import Adapter
from adapter.llama import LlamaAdapter

# model_type in config.json -> adapter
ADAPTERS: dict[str, type[Adapter]] = {
    "llama": LlamaAdapter,
}


def adapter_class(model_path: str, model_type: str | None = None) -> type[Adapter]:
    """Pick the adapter by model_type (defaults to the one in config.json)"""
    if model_type is None:
        with open(os.path.join(model_path, "config.json"), encoding="utf-8") as f:
            model_type = json.load(f)["model_type"]
    if model_type not in ADAPTERS:
        raise KeyError(f"No adapter for model_type '{model_type}'. Available: {list(ADAPTERS)}")
    return ADAPTERS[model_type]
