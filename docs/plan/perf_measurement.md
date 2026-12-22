# 性能测量方案

目标：对一个已经适配的模型，在单卡上测出 prefill 和 decode 的耗时。数据必须在 warmup 之后采集，能代表硬件稳定运行时的水平。

两个脚本，各回答一个问题：

| 脚本 | 回答 | 做什么 |
|---|---|---|
| `bench/perf.py` | 要多久 | 只计时，不挂 profiler。每个配置重复测很多次，剔除极端值后，从剩下的样本中**挑一次真实测量**作为代表样例 |
| `bench/prof.py` | 时间花在哪里 | 先按 `perf.py --generate` 的流程计时一轮，再用 nsys 或 torch.profiler 多跑一次完整生成做拆解 |

profiler 会拖慢 CPU 侧（TinyLlama base 配置下，torch.profiler 那次运行的墙钟：prefill +27%，decode 每步 +60%），但几乎不影响每个 kernel 的 GPU 时长。所以墙钟只取不挂 profiler 的计时，profiler 只用来拆解。`prof.py` 自己先计时，是为了让两组数字来自同一个进程、同一组参数、同一个时钟。

`perf.py` 有两种模式：
- **扫参**（默认）：在一组 batch 和长度上单独测 prefill 和 decode，看规模变化时的趋势（第 1–2 节）。
- **整次生成**（`--generate`）：真跑一次 prefill，接着连续 decode T 步，看一次完整推理（第 4 节）。`prof.py` 只有这种模式。

核心流程不随模型变化（`bench/run.py` 是两个脚本共用的跑法，`bench/report.py` 是输出），每个模型家族在 `adapter/<家族>/` 下写一个适配器（`Adapter` 子类，注册进 `adapter/__init__.py` 的 `ADAPTERS`）。负载和运行时参数的命令行定义在 `runspec/args/cli.py`。

各优化版本在默认参数下的结果记在 `bench/bench_log.md`。

---

## 1. 参数

所有参数都通过命令行传入，下表只是默认值，换模型、换负载时按需调整。

| 参数 | 默认值 | 说明 |
|---|---|---|
| `--prefill-bs` | `1` | prefill 的 batch |
| `--prefill-lens` | `128,512,1024,2048` | prompt 长度；超过 `max_position_embeddings` 的值自动跳过 |
| `--decode-ctx` | `512,2048` | decode 时每条序列已有的上下文长度 |
| `--decode-bs` | `1,4,16,64,128` | decode 的 batch；超过 `max_seqs_in_block_table` 或 KV block 不够时自动跳过 |
| `--warmup` | `5` | 每个配置的 warmup 次数（`--generate` 和 `prof.py` 下默认 2 次完整生成） |
| `--iters` | `30` | 每个配置的测量次数（`--generate` 和 `prof.py` 下默认 10 次完整生成） |
| `--gpu-mem` | `0.5` | `gpu_mem_utilization`，不占满整张卡 |

- 直接调用 `model.forward`（数据面），不经过 `Engine`，以免把调度和分词的开销算进来。
- Decode 不需要先跑一遍真实的 prefill：直接把 `decoding_seq_lens` 设成目标长度。KV 里是垃圾数据，但读写量和真实情况一样。每个配置测完后调用 `free_seqs_resources`。
- 运行时：用 `CUDA_VISIBLE_DEVICES=2`，跑之前确认这张卡空闲。Python 用 `/data/yqj/envs/engine/bin/python`。dtype 是 fp16（swiftLLM 当前写死）。

## 2. 计时与选样例

每个配置按同一套流程：

```
warmup N 次          # 让 Triton 编译、cuBLAS 选算法、GPU 升频都完成
重复 M 次：
    synchronize → t0 → model.forward(...) → synchronize → t1
    记录 (t1 - t0)
```

每个配置开始和结束时，各用 `nvidia-smi --query-gpu=clocks.sm,temperature.gpu` 记一次 SM 频率和温度。engine 环境里没有 `pynvml`，没法在每次测量之间低开销地读频率；要装的话属于新增依赖，需要先决定。

**选代表样例**：

1. **剔除极端值**：按 IQR 规则，`[Q1 − 1.5·IQR, Q3 + 1.5·IQR]` 之外的样本都去掉。
2. **找中心**：取剩余样本的**中位数**。
   - 不用众数：耗时是连续值，算众数得先分箱，箱宽怎么定都带主观性。
   - 不用平均值：decode 的耗时分布通常右偏，剔除极端值之后，平均值仍然会被尾部拉高。
3. **选样例**：在剩余样本中，挑耗时离中位数最近的**那一次真实测量**（几次一样近时取靠前的一次），报告它的序号和耗时。

**结果表**：每个配置一行。

```
| 配置 | 样例 # | 耗时 ms | tokens/s | 保留/总数 | 保留范围 ms | SM MHz 起/止 |
| prefill_bs1_L512 | 17 | ... | ... | 28/30 | ...–... | ... |
| decode_bs16_ctx512 | 9 | ... | ... | 29/30 | ...–... | ... |
```

「保留范围」是剔除极端值后剩余样本的最小值到最大值，用来判断这个样例有没有代表性：范围很宽说明这一组本身就不稳，要重测。

## 3. nsys（`prof.py --nsys`）

只录一次完整生成：`prof.py` 先 warmup、计时（这时 capture 还没开始），再调用 `torch.cuda.profiler.start()`，每个配置跑一次带 NVTX 的完整生成，最后 `stop()`。NVTX 的名字见第 4 节。

```bash
CUDA_VISIBLE_DEVICES=2 nsys profile -t cuda,nvtx -c cudaProfilerApi --capture-range-end=stop \
    -o bench/nsys/<名字> <python> bench/prof.py --model-path <模型> --nsys
```

计时是在 nsys 进程里、capture 开始之前做的，nsys 注入也会拖慢这部分：TinyLlama、64,4,1、GPU2、SM 2190 MHz 下对比过一次，prefill 13.97 → 14.75 ms，decode 14.57 → 15.56 ms/步，都慢约 6–7%。所以 `--nsys` 结果里的计时表只作参考，耗时以 `perf.py` 为准。

| 看什么 | 用途 |
|---|---|
| `cuda_gpu_kern_sum` | 这一次测量里各个 kernel 的耗时占比。把 Total Time 一列加起来，就是 GPU 真正在算的时间；它和墙钟时间的差值，大致就是 GPU 空等的时间（CPU 准备输入、kernel launch 开销） |
| `nvtx_gpu_proj_sum` | 这一次测量里，从第一个 GPU 操作开始到最后一个结束的时间跨度。kernel 之间的空隙也算在里面，所以它不等于 GPU 的忙碌时间 |
| GUI 时间线 | 跳到第 k 个范围，看 kernel 之间有没有空隙；decode 的 attention 跑在另一条 stream 上（`decoding_piggyback_stream`） |

capture 范围里每一步的耗时会明显变长（TinyLlama 上 decode 从约 14 ms 涨到约 27 ms），因为每次 kernel launch 都要被跟踪。所以 nsys 只看时间花在哪里。

## 4. 整次生成（`--generate`）

固定 prompt 长度 L、decode 步数 T、batch B。先 prefill L 个 token，然后连续 decode T 步，每一步都把上一步采样出的 token 喂回去，KV 真实增长。第 i 步 decode（从 1 数）时，序列长度是 L+i。prefill 本身也会采样出一个 token，所以一共生成 T+1 个 token。

```bash
# 计时：warmup 2 次完整生成，再测 10 次，按整次总耗时选代表样例
CUDA_VISIBLE_DEVICES=2 <python> bench/perf.py --model-path <模型> --generate            # 默认 base = 1024,256,1
CUDA_VISIBLE_DEVICES=2 <python> bench/perf.py --model-path <模型> --generate chat 512,128,4
```

`prof.py` 的 `--generate` 用法相同，不写时就是 base。`--generate` 后面可以跟 `L,T,B`，也可以跟预设名，几个一起写就跑几个。超过 `max_position_embeddings` 的自动跳过。

| 预设 | L, T, B | 场景 |
|---|---|---|
| `base` | 1024, 256, 1 | 默认 |
| `chat` | 128, 512, 1 | 短问长答，decode 占大头 |
| `rag` | 1536, 128, 1 | 长 prompt 短回答，prefill 占比变大 |
| `batch16` | 1024, 256, 16 | 多条序列一起 decode |

结果表每个配置一行：总耗时、prefill、decode 合计、decode 每步平均和中位数、首步/末步、decode tokens/s。`.csv` 里有每一次生成的每一步耗时，可以画 decode 耗时随上下文变长的曲线。

`prof.py --nsys` 的 NVTX 范围有三层名字，结果 `.md` 里会写好对应的命令：

| 范围 | 内容 |
|---|---|
| `<名字>/0` | 整次生成，如 `gen_L1024_T256_bs1/0` |
| `<名字>_prefill/0` | prefill |
| `<名字>_decode/<k>` | 第 k 步 decode，k 从 0 数，共 T 步 |

**按 kernel 拆分（`prof.py --torch`）**：计时跑完之后，再用 `torch.profiler` 单独跑一次完整生成，在结果 `.md` 末尾追加每个 kernel 的耗时表，完整的 kernel 名字放在 `-kernels.csv` 里。

```bash
CUDA_VISIBLE_DEVICES=2 <python> bench/prof.py --model-path <模型> --torch                 # prefill 和 decode
CUDA_VISIBLE_DEVICES=2 <python> bench/prof.py --model-path <模型> --torch decode          # 只看 decode
```

- `prefill`：整次 prefill 里每个 kernel 的耗时。
- `decode`：T 步加起来，再平均到每一步。
- 每张表都附一行「kernel 合计 vs 计时表里这一阶段的墙钟时间」，两者的差大致就是 GPU 空等的时间。
- 另附一张 GEMM 按形状拆开的表，来自 `aten::mm`，输入是 [tokens, in] x [in, out]。从形状就能认出是哪个投影。
- profiler 下墙钟时间会变长，但每个 kernel 的时长基本不受影响。墙钟时间仍以计时表为准。
- `--torch` 和 `--nsys` 只能选一个，两者都用 CUPTI。

**理论 vs 实测（JSON，给 `docs/viz/model_arch.html` 用）**：`prof.py --torch` 还会按逻辑算子（q_proj、rmsnorm、attention……）汇总，写成 JSON。

- 每个算子的理论下限 = max(FLOPs ÷ 峰值算力, 字节 ÷ 带宽)。FLOPs 和字节的公式在 `adapter/<家族>/cost.py`，峰值在 `runspec/hardware/`：纸面值来自白皮书，本机实测值由 `runspec/hardware/measure.py` 生成。
- 实测 kernel 按发射顺序对到算子上（`adapter/attribution.py`），模型代码里不加任何标注。对不上的那一步会单独报告，不参与平均。
- 每个算子的 CPU 时间 = 它的各次 launch 调用距上一次 launch 调用的间隔之和。这是在 profiler 下测得的，会偏大，只看相对大小。
- `bench/results/<模型>.latest.json`：每次运行都覆盖，不进 git。
- `--save-baseline` 另外写 `bench/baseline/<模型>.json`：进 git；已存在时不覆盖，除非加 `--overwrite-baseline`。一次运行里写了多个 spec 时，只保留第一个。

```bash
CUDA_VISIBLE_DEVICES=2 <python> runspec/hardware/measure.py          # 每张卡测一次上限
CUDA_VISIBLE_DEVICES=2 <python> bench/prof.py --model-path <模型> --torch --save-baseline
python -m http.server 8000 --bind 127.0.0.1                          # 仓库根目录；然后打开 localhost:8000/docs/viz/model_arch.html
```

## 5. 文件放哪里

```
bench/perf.py                              计时脚本
bench/prof.py                              计时 + 剖析脚本
bench/run.py, bench/report.py              两个脚本共用的跑法和输出
bench/bench_log.md                         各优化版本在默认参数下的结果（进 git）
bench/results/YYYY-MM-DD-<模型>[-gen|-prof|-nsys].md   结果表，加上 commit、GPU、频率和完整命令
bench/results/YYYY-MM-DD-<模型>[...].csv    所有原始样本，方便以后复查剔除和选样例的过程
bench/results/<模型>.latest.json            prof.py --torch 每次覆盖
bench/baseline/<模型>.json                  prof.py --torch --save-baseline，进 git，写入后不再改
bench/nsys/                                 .nsys-rep 文件，不进 git
```

## 6. 不做的事

- 不锁频（`nvidia-smi -lgc` 需要 root，而且会影响机器上的其他人）。只记录频率；如果一个配置开始和结束时的 SM 频率差别明显，说明测量期间降过频，这一组要重测。
- 不对整个程序跑 ncu。只有 nsys 找到热点 kernel 之后，再按 kernel 名过滤，单独测几次 launch。
