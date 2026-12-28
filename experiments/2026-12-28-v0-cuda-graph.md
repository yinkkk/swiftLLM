# 2026-12-28 · v0 CUDA Graph：decode 一步录成一张 graph

CUDA graph : **全局固定，区域自由**

## 问题
TinyLlama base（1024,256,1）
eager decode 每步墙钟 16.24 ms（2026-12-28，GPU2，2190 MHz，服务器负载约 12；baseline 2026-12-21 为 14.63 ms），
而 GPU busy 只有约 2.9 ms/步（baseline 的 torch.profiler 拆分）。
剩下的时间去了哪？把 decode 一步录成 CUDA Graph、每步只 replay，能省掉多少？

## 我的猜测和预测（动手前写，测完不许改）
- 猜测：
- 预测：v0 每步 decode 会变成 _2.9-3.0___ ms，依据：GPU不用在等待CPU发射指令

## 改什么
`megakernel/graph.py`，在 `megakernel/adapter.py` 的 `IMPLS` 里注册为 `graph`。

v0 第 1 步：graph 里放不下的东西

| 位置（文件:行） | 是什么 | 属于哪类 | 为什么 graph 里不能这样 |
|---|---|---|---|
| | | | |

对于TinyLlama-1.1B 而言 基本上没有graph放不下的东西 除了batchsize以外的东西 都是固定的 可以进graph的 而且通过静态buffer 我们可以让达到 cuda graph的要求

## 环境与方法
- GPU：
- SM 频率：
- commit：
- 模型 / batch / 序列长度 / dtype：TinyLlama-1.1B-Chat-v1.0 / 1 / prompt 1024 + decode 256 / fp16
- warmup 和测量次数：2 次完整生成 + 10 次（`megakernel/bench.py` 默认）
- baseline：

## 实测
| 配置 | 中位数 | p90 | 相对 baseline |
|---|---|---|---|

## 差在哪、为什么
