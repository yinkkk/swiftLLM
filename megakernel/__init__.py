"""
Decode megakernel for TinyLlama (docs/plan/megakernel.md).

    megakernel/adapter.py   MegaLlamaAdapter: prefill stays eager, decode goes to the chosen impl
    megakernel/bench.py     timing, same method as bench/perf.py --generate
    megakernel/tests/       end-to-end token / logits check against the eager reference

This package may import swiftllm, adapter, bench and runspec; none of them imports it.
"""
