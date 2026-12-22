# 性能记录

每个优化版本一行，用户要求时追加。只记默认参数下的结果，换参数的对比放实验卡。

- 参数：`base`，即 L=1024（prompt）、T=256（decode 步数）、B=1；fp16；单卡 RTX 4090，优先 GPU2
- 来源：`bench/perf.py --generate`（不挂 profiler）的代表样例；`prof.py --torch` 计时部分的流程相同，也可以用
- TTFT：prefill 这一步的墙钟，从发起 forward 到采样出第一个 token 并回到 CPU；不含分词、调度、排队。这个脚本里它和 prefill 耗时是同一个数，所以 prefill 一栏记吞吐
- prefill tokens/s = L × B ÷ TTFT
- decode ms/token：T 步 decode 的平均每步耗时（结果表里"decode 每步 ms 平均"）；B=1 时每步生成 1 个 token
- SM MHz 是测量开始/结束时的频率；两者差别明显说明降过频，要重测

## TinyLlama-1.1B-Chat-v1.0

| 日期 | commit | 版本 / 改了什么 | TTFT ms | prefill tokens/s | decode ms/token | decode tokens/s | GPU | SM MHz | 来源 |
|---|---|---|---|---|---|---|---|---|---|
| 2026-12-21 | 431b550 | baseline（刚跑通） | 20.18 | 50,754 | 14.63 | 68.4 | 2 | 2190/2190 | `bench/baseline/TinyLlama-1.1B-Chat-v1.0.json` 的 `timing` |
