# megakernel：TinyLlama 每步 decode 一次 launch（一周计划）

> 2026-12-27 定。路线、代码位置由用户决定；标注"AI 的选择"的地方用户可以推翻。

## 意图

用 Triton 写一个 decode megakernel，但首要产出是**过程本身**：第 0 版怎么写，怎么分析瓶颈，怎么在几个优化方案里取舍，怎么动手优化。代码排第二。

核心 kernel 两人一起写：用户会的自己写；不会的 AI 按提示阶梯指导（L1 反问 → L2 指路 → L3 骨架；L4 完整代码只在用户开口时给）。每一版配一张实验卡（`templates/experiment.md`），分析和决策练在卡上。顺带积累工程概念（静态 buffer、graph capture、grid 同步……），基础知识边干边学。

## 出发点（baseline，`bench/baseline/TinyLlama-1.1B-Chat-v1.0.json`）

TinyLlama，base 配置（1024,256,1），fp16，GPU2，2190 MHz，commit 431b550：

| 量 | 数值 | 含义 |
|---|---|---|
| decode 墙钟 | 14.63 ms/步 | 不挂 profiler |
| decode GPU busy | 2.875 ms/步 | 约 80% 的时间 GPU 在等 CPU |
| 每步 kernel 数 | 约 290 | 22 层 × 13 个 + 头尾 + 框架小 kernel |
| decode 带宽下限 | ≈ 2.42 ms/步 | 权重约 2.2 GB ÷ 实测 908 GB/s；GPU busy 已达到它的 84% |
| 每步框架 CPU | 约 1.9 ms | 挂 profiler 测的，偏大：建张量、HtoD 拷贝、分配 block、`.tolist()` |

所以这一周要攻的是那 80%：host 开销和 kernel 之间的空泡，不是 kernel 本身的效率。

## 目标 / 非目标 / 反目标

- **目标**
  - 走完 v0 → v1 →（v2）的阶梯，每一版都有：可复现的计时、正确性证据、一张实验卡；
  - 能说清 14.63 ms 里每一块去了哪。
- **非目标**
  - B > 1、prefill、多卡；
  - 别的模型、量化；
  - 并进引擎（以后再定：并进 `RuntimeArgs` 或做成独立 feature）。
- **反目标**（即使跑得更快也算失败）
  - 核心 kernel 由 AI 写完、用户只看；
  - 为了数字放宽正确性，或者测量路径和 baseline 不一致；
  - 把服务器跑绷（OOM、过热）。

## 约束

- 时间：约 15 小时（每次 2–3 小时），按阶段推进，不按天切。
- 硬件：单卡 RTX 4090（sm_89，128 SM），优先 GPU2。`--gpu-mem` 保持默认 0.5，测量时记录 SM 频率。
- 负载：TinyLlama，B=1，fp16，上下文 ≤ 2048；模型形状写成 `tl.constexpr`。
- 环境：engine 环境现有的 torch 2.11、triton 3.6，不加依赖。

## 路线（Approaches）

**怎么搭**，考虑过三种：

| | 做法 | 结论 |
|---|---|---|
| **阶梯式（选定）** | v0 CUDA Graph → v1 每层一个 persistent kernel → v2 整个模型一次 launch → v3 细粒度依赖 / 预取 | 用户选。每一版都能单独量出收益来自哪里；出了 hang，范围只在一层；v0 正好学静态 buffer 这类工程概念 |
| 直接一发到底 | v0 就是整步一次 launch，每个算子后面跟一个全局 barrier | Triton 时间最多，但要写完全部算子才能端到端跑对（大约用掉一半预算），hang 很难定位 |
| 解释器式（Hazy Research / MPK） | host 生成指令表，kernel 按 opcode 分派 | Triton 会把所有分支编译进一个函数，寄存器按最重的分支分配；15 小时做不完。留作最后读论文时的对照 |

**放在哪**，考虑过两种：

| | 做法 | 结论 |
|---|---|---|
| **独立目录 `megakernel/`（选定）** | 不改引擎；复用 swiftLLM 的权重、KV cache 和 bench 的计时 | 用户选：清爽，作为一个特色 feature 展示；以后可以并进引擎 |
| 并进引擎 | `RuntimeArgs` 加 `decode_impl`，在 `model.py` 里分派 | 要改三个公共接口；暂不做 |

## 版本阶梯

按阶段推进，一个阶段做完（满足完成标准、实验卡写完）再进下一个，不按天切。每一版的结果都用同一条命令、同一条测量路径得到（见"测量与对照"）。

### 准备 · 脚手架（AI 写）

1. `megakernel/adapter.py`、`megakernel/bench.py`：`--impl eager` 先能跑通。
2. 对账：`--impl eager` 测出的 decode 每步耗时要和 bench_log 里的 14.63 ms 对得上（同卡、同频率）。对不上，先查测量。
3. 端到端正确性测试的框架：记录 eager 的 256 步 token 和 logits，作为后续各版的标准答案。

### v0 · CUDA Graph

- **做什么**：B=1 的 decode 一步（22 层 + final norm + lm_head + argmax）录成一张 CUDA Graph，每步拷入输入后 replay。prefill 仍走 eager。
- **步骤**：
  1. 列出 decode 一步里所有"每步新建"的张量和"每步变化"的 Python 整数（对着 `model.py` 的 `forward` 和 `post_layer` 找）。
  2. 把它们换成静态 buffer，或者放进 graph 里从静态 buffer 算出来。
  3. 把 paged attention 的 `seq_block_size`、`num_seq_blocks` 固定下来。
  4. 先 warmup，再 capture，然后 replay；验证 256 步 token 一致，再计时。
- **要处理的坑**（都在 `swiftllm/worker/model.py` 的 `forward` 里，v0 在 `megakernel/` 里重建，不改原文件）：
  - 每步按 `max_decoding_len` 算出的 `seq_block_size`、`num_seq_blocks` 决定 paged attention 的 grid。graph 录完后 grid 就固定了，必须按上下文上限固定下来，多出来的 CTA 靠 `decoding_seq_lens` 做 mask。
  - `torch.tensor(list)`、`_cos_cached[position_indices]`、`post_layer` 里的 `torch.cat` / `arange` 每步都会新建张量。
  - `allocate_blocks_for_seqs` 带有 Python 逻辑，留在 graph 外面，每次 replay 前单独跑。
- **学到的概念**：静态 buffer、graph 对地址和形状的要求、内存池、launch 配置为什么不能每步变。
- **完成标准**：256 步 token 和 eager 完全一致（replay 的是同一批 kernel，预期逐位一致，用输出证明）；有计时。
- **实验卡**：14.63 ms 里有多少是 Python 开销？固定 `seq_block_size` 在短上下文时多花了多少？

### v1 · 每层一个 persistent kernel

- **步骤**：
  1. **grid barrier 小例子**：persistent kernel + 原子计数器 + 自旋。故意造出一次 hang（CTA 比能同时驻留的多），理解为什么会卡死，并由此定下 persistent grid 开多少个 CTA。
  2. **GEMV 设备函数**：`@triton.jit` 函数，单独包一层 kernel 和 cuBLAS gemv 比带宽。
  3. **其余设备函数**：RMSNorm（带残差）、RoPE + 写 KV、paged attention（decode，单条序列）、SiLU×mul。每个都对照 torch 参考实现。
  4. **定容差**（决策点）。
  5. **拼成一层**：22 次 launch，每次一层，层内依次做 norm → qkv+rope+写 KV → attention → o+残差 → norm → up_gate+silu → down，阶段之间用 grid barrier。lm_head + argmax 先沿用 eager，或者单独一个 kernel。
- **完成标准**：每个设备函数都有对照测试；端到端 token 一致性按第 4 步定的容差判断；有计时。
- **实验卡**：
  - 第 2 步：我写的 GEMV 能跑到带宽的百分之多少？
  - 第 5 步：和 v0 比快了还是慢了，为什么？

### v2 · 整个模型一次 launch

- **步骤**：
  1. 用 nsys 看 v1 每个阶段和每个 barrier 的耗时。
  2. 把 22 层合成一次 launch，层与层之间也用 barrier。
  3. 考虑把 lm_head + argmax 也放进来。
- **完成标准**：同 v1。
- **实验卡**：去掉 22 次 launch 之后又省了多少？barrier 一共花了多少？离 2.42 ms 的下限还差多少，差在哪？

### v3 · 看完 v2 的数据再定

候选：按 tile 的依赖计数器代替全局 barrier；等 barrier 时预取下一阶段的权重。做不做、做哪个，由用户看完 v2 的分析后决定。

### 砍线

15 小时里，v2 是偏乐观的估计。时间不够时就停在 v1 加上完整的分析，v2 顺延，不压缩正确性验证。

## 测量与对照

- **计时**：沿用 `bench/run.py` 的 `time_generations` 和 `bench/report.py` 的 `write_gen`，所以测量方法、代表样例的选法和 `perf.py --generate` 完全相同（见 `perf_measurement.md`）。
- **eager 也用同一个脚本测**：`megakernel/bench.py --impl eager|graph|layer|mega`。eager 的数应该和 bench_log 里的 14.63 ms 对得上；对不上，先查测量，再谈优化。
- **每步都把 token 同步回 CPU**（和 eager 的 `.tolist()` 一样），保证对比公平；真实服务也需要每步拿到 token。（AI 的选择。不同步能再省多少，可以作为某张实验卡的一个问题单独量。）
- **剖析**：nsys 看时间线（launch 间隙、barrier 等待），ncu 看单个 kernel 的带宽。
- **记录**：结果放 `bench/results/`，tag 里带上 impl；每一版的默认参数结果在用户要求时写进 `bench/bench_log.md`，"来源"一栏注明 `megakernel/bench.py`。

## 正确性

- 标准答案：同一份权重、同一个 prompt 下，swiftLLM eager 的 256 步贪心输出，以及每步的 logits。
- v0 要求 token 逐个一致。
- v1 起要用自己写的 kernel，累加顺序会变，logits 不会逐位一致。**容差到时按决策点定**（数值容差归用户），写死在测试里，用注释写明依据。

## 目录（AI 的选择，开工时可调整）

```
megakernel/
  README.md        这个 feature 是什么、怎么跑、各版本的结果（随版本更新）
  adapter.py       MegaLlamaAdapter(LlamaAdapter)：prefill 走 eager，decode 交给选定的 impl
  graph.py         v0：静态 buffer + CUDA Graph
  kernels/         Triton：barrier、gemv、layer（v1）、model（v2）
  bench.py         计时脚本，复用 bench/run.py、bench/report.py
  tests/           pytest：设备函数对照 torch；端到端 token 对照 eager
```

依赖方向：`megakernel/` 可以 import `swiftllm`、`adapter`、`bench`、`runspec`，反过来不行。实验卡放 `experiments/YYYY-MM-DD-*.md`。

## 分工（AI 的选择）

| 部分 | 谁写 |
|---|---|
| 计时脚本、测试框架、adapter 子类、README | AI 写，用户 review |
| v0 静态 buffer 和 graph capture | 用户主写，AI 按阶梯指导 |
| Triton：barrier 小例子、GEMV、各阶段设备函数、合成 kernel | 用户主写，AI 按阶梯指导；用户明确说不会的部分，AI 先讲概念再给骨架 |
| 实验卡 | 预测、"差在哪"由用户写；环境和实测数字由 AI 填 |

## 留给实现时再定

- `seq_block_size` 固定成多少（影响短上下文时空 CTA 的数量），v0 实测后选；
- persistent grid 用多少个 CTA（128 个 SM，每个 SM 驻留几个），v1 第 1 步的小例子会给出依据；
- lm_head（32000 × 2048）放在 megakernel 里，还是单独一个 kernel；
- 以后要不要并进引擎（用户的决定）。
