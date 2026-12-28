# megakernel

TinyLlama 的 decode 从"每步约 290 次 launch"一路压到"每步一次 launch"。计划、版本阶梯和分工见 `docs/plan/megakernel.md`。

不改引擎：prefill 走 swiftLLM 原来的 eager 路径，decode 交给 `--impl` 选定的实现。权重、KV cache、block 管理都用 swiftLLM 自己的。

## 怎么跑

都在服务器的仓库根目录下执行，`CUDA_VISIBLE_DEVICES` 换成空闲的卡。

```bash
PY=/data/yqj/envs/engine/bin/python
M=models/TinyLlama-1.1B-Chat-v1.0

# 1. 录标准答案：eager 的 257 步 token（prefill + 256 步 decode）和每步 logits
#    → megakernel/tests/ref/（不进 git，约 16 MB）；换卡、换 torch 版本后重录
CUDA_VISIBLE_DEVICES=2 $PY megakernel/tests/reference.py --model-path $M

# 2. 正确性：每个 impl 的 token 和标准答案逐个比；eager 的 logits 逐位比
CUDA_VISIBLE_DEVICES=2 $PY -m pytest megakernel/tests -v

# 3. 计时：测量方法和结果文件与 bench/perf.py --generate 完全相同
CUDA_VISIBLE_DEVICES=2 $PY megakernel/bench.py --model-path $M --impl eager
```

结果写在 `bench/results/<日期>-<模型>-<impl>-gen.md`。

## 加一个 impl

在 `megakernel/adapter.py` 的 `IMPLS` 里注册 `名字 -> factory(model)`。`factory` 在权重和 KV cache 准备好之后调用一次，返回一个 decode 函数，签名和只做 decode 时的 `LlamaModel.forward` 相同：

```python
decode(input_ids_list, seq_ids_list, decoding_seq_lens_list) -> list[int]
```

返回值是每条序列的下一个 token，并且已经回到 CPU（eager 每步都 `.tolist()`，各 impl 也要这样，计时才公平）。注册之后 `bench.py --impl` 和 pytest 会自动带上它。

## 各版本结果

| impl | 版本 | decode ms/步 | 正确性 | 结果文件 |
|---|---|---|---|---|
| eager | 对照（swiftLLM 原路径） | 16.24（2026-12-28，GPU2，2190 MHz，服务器负载约 12；同时段 `perf.py` 16.20 / 16.96） | 标准答案本身；跨进程 token、logits 逐位一致 | `2026-12-28-TinyLlama-1.1B-Chat-v1.0-eager-gen.md` |
