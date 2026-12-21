我们需要把所有的model和缺失的算子写一遍 然后run起来

> 资料来源（2026-12-21）：服务器 `/data/yqj/models/*` 的 `config.json`、safetensors 权重名与 shape，
> 以及 engine 环境里 transformers 5.27 的建模代码（`modeling_qwen3_5.py` / `modeling_qwen3_vl.py` /
> `modeling_gemma4.py`）和 MiniCPM-V 自带的 `modeling_minicpmv.py`。

---

# 第一部分：模型

## 0. 总览

| 模型 | 文本骨干 | 层数 | hidden | Q/KV 头 | head_dim | FFN | 词表 | 多模态 | 状态 |
|---|---|---|---|---|---|---|---|---|---|
| TinyLlama-1.1B-Chat | Llama | 22 | 2048 | 32/4 | 64 | 5632 SiLU | 32000 | 无 | **已支持，已跑通** |
| Llama-3.2-1B | Llama3 | 16 | 2048 | 32/8 | 64 | 8192 SiLU | 128256 | 无 | 代码支持；服务器上没有权重，未验证 |
| Qwen3-VL-4B-Instruct | Qwen3 (+mRoPE) | 36 | 2560 | 32/8 | 128 | 9728 SiLU | 151936 | 图像/视频 | 未支持 |
| MiniCPM-V-4.5 | Qwen3-8B | 36 | 4096 | 32/8 | 128 | 12288 SiLU | 151748 | 图像/视频 | 未支持 |
| Qwen3.5-4B | 混合：GatedDeltaNet + 门控注意力 | 32（24 线性 + 8 全注意力） | 2560 | 16/4 | 256 | 9216 SiLU | 248320 | 图像/视频 | 未支持 |
| Gemma-4-E2B-it | Gemma4：滑窗/全局交替 + KV 共享 + PLE | 35（28 滑窗 + 7 全局） | 1536 | 8/1 | 256 / 512 | 6144 或 12288 GELU-tanh | 262144 | 图像/视频/音频 | 未支持 |

所有权重都是 bf16。从改动量看：Qwen3-VL ≈ MiniCPM-V（文本部分）< Qwen3.5 < Gemma4。

每 token 的 KV cache 大小（fp16/bf16）：

| 模型 | 需要 KV 的层 | KV / token | 另外 |
|---|---|---|---|
| TinyLlama | 22 | 22 KB | |
| Qwen3-VL-4B | 36 | 144 KB | |
| MiniCPM-V-4.5 | 36 | 144 KB | |
| Qwen3.5-4B | 8 | 32 KB | 每条序列还有固定大小的线性注意力状态：24 层 × 2 MiB（fp32）≈ **48 MiB/序列**，另有 conv 状态约 1.2 MB |
| Gemma-4-E2B | 15（后 20 层复用） | 18 KB | 12 个滑窗层最多只需保留 512 个 token |

---

## 1. 框架现状（swiftLLM 已支持的 Llama 路径）

### 1.1 结构

```
x = embed(ids)
for layer in layers:                        # 所有层结构相同
    x, r = fused_add_rmsnorm(x, r, w_attn)  # 残差加法与 RMSNorm 融合
    q, k, v = x@Wq, x@Wk, x@Wv
    q, k = rope(q, k)                       # 全维度 rotate_half
    store_kvcache(k, v)
    o = flash_attn_varlen(q,k,v)  (prefill)  /  paged_attention(q, cache)  (decode)
    o = o @ Wo
    o, r = fused_add_rmsnorm(o, r, w_ffn)
    x = (silu(o@Wg) * (o@Wu)) @ Wd
logits = rmsnorm(x_last) @ W_lm ;  token = argmax(logits)
```

### 1.2 已支持的配置

- `model_type == "llama"`，`hidden_act == "silu"`
- RoPE：默认 RoPE，以及 Llama3 的 `rope_scaling`（low/high freq factor）
- GQA
- tied embedding：只靠"`rope_scaling` 是 dict 就当作 llama3.2"来猜，没有读 `tie_word_embeddings`
- prefill 和 decode 混合 batch，decode 的注意力放在单独的 stream 上
- paged KV cache，支持 CPU swap

### 1.3 硬编码的假设（这些都是适配新模型时要改的地方）

| 假设 | 代码位置 | 会被哪些模型打破 |
|---|---|---|
| `head_dim = hidden_size / num_heads` | `model_config.py` | Qwen3-VL（实际 128，按公式算是 80）、Qwen3.5、Gemma4 |
| `q_proj`/`o_proj` 的 shape 是 `hidden × hidden` | `weight.py` | 除 MiniCPM 外全部 |
| 权重前缀是 `model.` | `weight.py` | Qwen3-VL/3.5、Gemma4 是 `model.language_model.`，MiniCPM 是 `llm.model.` |
| 所有层同构 | `model.py` / `transformer_layer.py` | Qwen3.5（两种层）、Gemma4（两种层，head_dim 不同，后 20 层没有自己的 KV） |
| 单个 KV 张量 `[blocks, layers, kv_heads, block, head_dim]` | `model.py` / `kvcache_mgmt.py` | Qwen3.5（只有 8 层要 KV）、Gemma4（256/512 两种 head_dim，只有 15 层要 KV） |
| 只用 fp16（bf16 权重加载时转成 fp16），kernel 里写死 `tl.float16` | 多个 kernel | 全部（Gemma 系在 fp16 下激活值容易溢出） |
| RMSNorm 的 `hidden_size` 必须是 2 的幂（Triton 的 `tl.arange` 限制） | `rmsnorm.py` | Qwen3-VL/3.5（2560）、Gemma4（1536） |
| 采样只有 argmax | `post_layer.py` | 跑 baseline 可以接受，做服务时需要补 |
| 只有文本 | | 所有 VL 模型的视觉部分 |

---

## 2. Qwen3-VL-4B-Instruct

**文本部分 = Qwen3 + mRoPE**，是和 Llama 最接近的一个，建议**第一个适配**。

- 层结构与 Llama 相同（pre-norm，SiLU 门控 MLP），区别有：
  - **QK-Norm**：`q_proj`/`k_proj` 之后、RoPE 之前，对每个头做 RMSNorm（维度 128，权重 `self_attn.q_norm` / `k_norm`，普通的 `x*w`）
  - head_dim 128，与 hidden/heads 无关；`q_proj` 2560→4096，`o_proj` 4096→2560
- RoPE：theta 5e6，全维度，**mRoPE interleaved**，`mrope_section=[24,20,20]`（T/H/W 三组位置交错分配到 64 个频率上）
  - **纯文本时 T=H=W，等价于普通 1D RoPE**，所以 baseline 先不用改 RoPE kernel
- tied embedding（`lm_head` = `embed_tokens`）
- 权重前缀 `model.language_model.`
- 多模态（第二阶段再做）：
  - 视觉塔：24 层 ViT，hidden 1024，16 头，LayerNorm，GELU-tanh MLP（非门控）
  - Conv3d patch embed（2×16×16），可学习位置编码（2304 个，需双线性插值），2D RoPE
  - patch merger（2×2 合并后过 MLP 投到 2560）
  - **DeepStack**：视觉第 5/11/17 层的特征分别加到 LLM 第 0/1/2 层输出中视觉 token 的位置上
  - 文本侧要算真正的 3D position id（视觉 token 的 T/H/W 各不相同）

## 3. MiniCPM-V-4.5

**文本部分 = Qwen3-8B**，与 Qwen3-VL 的文本层几乎一样，第二个适配。

- QK-Norm（维度 128），head_dim 128，GQA 32/8，RoPE theta 1e6，**普通 1D RoPE**，没有 rope_scaling
- **不** tie embedding，有独立的 `llm.lm_head.weight`
- 权重前缀 `llm.model.`
- `config.json` 里 `model_type=minicpmv`，LLM 参数直接平铺在顶层（没有 `text_config`）
- 多模态（第二阶段）：
  - SigLIP-400M 视觉塔（27 层，1152，patch 14，LayerNorm，GELU-tanh）
  - Resampler：64 个可学习 query 对视觉特征做 cross-attention，输出 64 个 token；4.5 版是 3D resampler，可以压缩视频帧
  - 图片按切片模式最多切 9 片，每片 64 个 token

## 4. Qwen3.5-4B

**混合架构**：每 4 层里 3 层 GatedDeltaNet（线性注意力）+ 1 层门控全注意力（`layer_types`，从 0 计第 3、7、11 …… 层是全注意力）。所有层都带 SiLU 门控 MLP。

### 4.1 共同点
- 所有 RMSNorm（层的 input/post_attention norm、final norm、q/k norm）都是 **zero-centered**：`x_norm * (1 + w)`，权重初始值是 0
- tied embedding；权重前缀 `model.language_model.`

### 4.2 全注意力层（8 层）
- Q 16 头，KV 4 头，head_dim 256
- **输出门控**：`q_proj` 2560→8192，每个头内部按 `[q(256) | gate(256)]` 交错排布（不是前一半 q、后一半 gate）
  - `o = attn(...) * sigmoid(gate)`，然后过 `o_proj`（4096→2560）
- QK-Norm（zero-centered，维度 256）
- **Partial RoPE**：只旋转前 64 维（`partial_rotary_factor=0.25`），theta 1e7，mRoPE interleaved `[11,11,10]`（纯文本时等价 1D）

### 4.3 GatedDeltaNet 层（24 层）
- 投影：
  - `in_proj_qkv` 2560→8192 = q(16×128) + k(16×128) + v(32×128)
  - `in_proj_z` 2560→4096
  - `in_proj_a`、`in_proj_b` 2560→32
- **因果深度卷积**：对 8192 个通道各做一个 kernel=4 的 1D 卷积（`conv1d.weight [8192,1,4]`，无 bias），之后接 SiLU
  - decode 时要保存每条序列最近 3 个时间步的输入（conv state）
- q/k **L2 归一化**，q 再乘 `1/sqrt(128)`；k 头 16 个、v 头 32 个，q/k 按 `repeat_interleave(2)` 扩展
- 门控：`beta = sigmoid(b)`，`g = -exp(A_log) * softplus(a + dt_bias)`（`A_log` 是 fp32）
- **Gated Delta Rule** 递推，状态 `S[32 头, 128, 128]`，fp32：
  ```
  S = S * exp(g_t)
  delta = beta_t * (v_t - S^T k_t)
  S = S + k_t ⊗ delta
  o_t = S^T q_t
  ```
  - prefill 用 chunk 形式（HF 实现的 chunk=64）；decode 是单步递推
- 输出：`RMSNormGated(o, z) = rmsnorm(o) * w * silu(z)`
  - 按 head_v_dim=128 做，权重 fp32；这里是普通的 `x*w`，不是 1+w
  - 之后过 `out_proj` 4096→2560
- 每条序列要维护固定大小的状态（不随长度增长），需要一套"状态槽"管理，跟 paged KV 是两套东西

### 4.4 其它
- MTP 层（`mtp.*`，1 层全注意力 + `fc 5120→2560`）用于投机解码，baseline 可以先忽略
- 视觉塔与 Qwen3-VL 基本相同（24 层，1024），但没有 DeepStack（`deepstack_visual_indexes=[]`）

## 5. Gemma-4-E2B-it

结构差异最多的一个。

### 5.1 层类型与形状

| 层 | 类型 | head_dim | Q/KV 头 | KV | MLP 中间维 |
|---|---|---|---|---|---|
| 0-3, 5-8, 10-13 | 滑窗（window 512） | 256 | 8/1 | 自己算；13 层存给后面共享 | 6144 |
| 4, 9, 14 | 全局 | 512 | 8/1 | 自己算；14 层存给后面共享 | 6144 |
| 15-34 中的滑窗层 | 滑窗 | 256 | 8/1 | **复用第 13 层的 KV** | **12288** |
| 19, 24, 29, 34 | 全局 | 512 | 8/1 | **复用第 14 层的 KV** | **12288** |

- `num_kv_shared_layers=20`：后 20 层不计算 K/V，只算 Q。checkpoint 里这些层仍然有 `k_proj/v_proj/k_norm` 权重，但 HF 不加载也不用
- 后 20 层是 `use_double_wide_mlp`，MLP 宽度翻倍

### 5.2 层内计算（sandwich norm）
```
h = h + post_attn_norm( attn( input_norm(h) ) )
h = h + post_ffn_norm( mlp( pre_ffn_norm(h) ) )            # mlp = gelu_tanh(x@Wg) * (x@Wu) @ Wd
h = h + post_ple_norm( (gelu_tanh(h @ W_gate) * ple_i) @ W_proj )   # Per-Layer Embedding
h = h * layer_scalar                                       # 每层一个标量
```
- RMSNorm 是普通的 `x*w`（不是 Gemma 2/3 的 1+w），在 fp32 里算

### 5.3 注意力
- q_norm、k_norm（带权重）+ **v_norm（不带权重的 RMSNorm）**，然后接 RoPE
- **`scaling = 1.0`**（不是 1/sqrt(d)）
- 滑窗层只看最近 512 个 token；全局层是完整的因果注意力
- RoPE 分两套：
  - 滑窗层：theta 1e4，256 维全旋转
  - 全局层：**proportional RoPE**，theta 1e6
    - 512 维里只有前 64 个频率非零，频率的分母用 512 算
    - 在 rotate_half 的配对方式下，被旋转的是维度 `i` 与 `i+256`（`i<64`），其余维度不变
    - 和 Qwen3.5 的"前 64 维连续旋转"不是一回事

### 5.4 嵌入与输出
- 主嵌入乘 `sqrt(1536)`（HF 里先转成 bf16 再乘）
- **Per-Layer Embedding（PLE）**：
  - `embed_tokens_per_layer` 是 262144 × 8960（=35×256）的查表，乘 `sqrt(256)`；这张表 **4.4 GiB**，约占文本权重的一半
  - `ple = (rmsnorm_256( embeds @ W_plm * 1536^-0.5 ).reshape(35,256) + table[ids]) * 2^-0.5`
  - 第 i 层用 `ple[:, i, :]`
- tied lm_head，词表 262144
- **final logit softcap**：`logits = 30 * tanh(logits / 30)`
- eos 有两个：`[1, 106]`

### 5.5 多模态（第二阶段）
- 视觉塔：16 层，768，RMSNorm，门控 GELU，QK-Norm，2D RoPE，pooler（3×3），**clipped linear**（每个线性层有 input/output 的 min/max 截断）
- 每张图固定 280 个 token
- 音频塔：12 层 Conformer 类结构，含 conv 和相对位置编码
- 视觉和音频都可以放到最后做

---

# 第二部分：Kernel

## 6. 已有 kernel

| # | kernel | 文件 | 实现 | 约束 / 备注 |
|---|---|---|---|---|
| 1 | embedding | `layers/pre_layer.py` | `torch.embedding` | |
| 2 | linear | `kernels/linear.py` | `F.linear`（cuBLAS） | 无 bias；QKV 没有合并，gate/up 已合并 |
| 3 | rmsnorm_inplace | `kernels/rmsnorm.py` | Triton | `x*w`；**hidden 必须是 2 的幂**；输出写死 fp16 |
| 4 | fused_add_rmsnorm_inplace | `kernels/rmsnorm.py` | Triton | 同上；`r=x+r, x=norm(r)` |
| 5 | rotary_embedding_inplace | `kernels/rotary_emb.py` | Triton | 全维度 rotate_half；cos/sin 按 token 预先 gather；要求 `head_dim/2` 和 GQA 组大小都是 2 的幂 |
| 6 | store_kvcache（prefill / decode） | `kernels/kvcache_mgmt.py` | Triton | 单个 KV 张量，所有层同构 |
| 7 | prefill attention | `transformer_layer.py` | `vllm_flash_attn.flash_attn_varlen_func`（FA2 2.6.2，自编 sm80） | FA2 **head_dim ≤ 256**；接口本身支持 `window_size`、`softcap`、`softmax_scale` |
| 7' | prefill_attention（自研） | `kernels/prefill_attn.py` | Triton | 目前没被调用（已注释掉）；写死 fp16 |
| 8 | paged_attention（decode） | `kernels/paged_attn.py` | Triton，两阶段（split-seq + reduce） | 每个 Q 头单独读 KV，没有利用 GQA 共享；不支持滑窗 |
| 9 | silu_and_mul_inplace | `kernels/silu_and_mul.py` | Triton | 要求 `ffn % 256 == 0`；写死 fp16 |
| 10 | block 表管理（set / unset / gather） | `kernels/block_mgmt.py` | Triton | |
| 11 | swap_blocks | `csrc/src/block_swapping.cpp` | C++/CUDA 扩展 | KV 在 CPU 和 GPU 之间换入换出 |
| 12 | argmax | `layers/post_layer.py` | torch | 贪心解码 |

## 7. 每个模型对 kernel 的需求

图例：✓ 直接可用　△ 需要改造　✗ 缺失，要新写　— 不需要

| kernel | TinyLlama | Qwen3-VL | MiniCPM-V | Qwen3.5 | Gemma4 |
|---|---|---|---|---|---|
| embedding | ✓ | ✓ | ✓ | ✓ | △ 乘 scale + PLE 查表 |
| linear | ✓ | ✓ | ✓ | ✓ | ✓ |
| RMSNorm（hidden） | ✓ | △ 2560 | ✓ | △ 2560 + (1+w) | △ 1536 |
| fused add + RMSNorm | ✓ | △ | ✓ | △ (1+w) | △ sandwich 结构，见 M3 |
| 每头 RMSNorm（QK-Norm） | — | ✗ | ✗ | ✗ (1+w) | ✗ 含无权重的 v_norm |
| RoPE | ✓ | ✓（纯文本） | ✓ | △ partial | △ 两套表 + proportional |
| KV 存储 | ✓ | ✓ | ✓ | △ 只有 8 层 | △ 异构 + 共享 |
| prefill 注意力 | ✓ | ✓ | ✓ | ✓ (d=256) | △ d=512 FA2 不支持；滑窗；scale=1 |
| decode 注意力 | ✓ | ✓ | ✓ | ✓ (d=256) | △ d=512；滑窗 |
| 注意力输出门控 sigmoid(gate)·o | — | — | — | ✗ | — |
| SiLU·mul | ✓ | ✓ | ✓ | ✓ | — |
| GELU-tanh·mul | — | — | — | — | ✗ |
| 因果 conv1d（varlen + 带状态 decode） | — | — | — | ✗ | — |
| Gated Delta Rule（chunk prefill + 递推 decode） | — | — | — | ✗ | — |
| RMSNormGated（norm·silu(z)） | — | — | — | ✗ | — |
| logit softcap | — | — | — | — | ✗ |
| 线性注意力状态槽管理 | — | — | — | ✗ | — |

## 8. 缺失 kernel 清单

### P0：跑通文本 baseline 必须要有的

| ID | kernel | 需要的模型 | 要点 |
|---|---|---|---|
| K1 | **RMSNorm 泛化** | Qwen3-VL/3.5、Gemma4 | 用 mask 支持非 2 的幂的维度（BLOCK 取 next_pow2）；加 `(1+w)` 和无权重两个变体；支持 bf16 输入输出 |
| K2 | **每头 RMSNorm（QK-Norm）** | Qwen3-VL、MiniCPM、Qwen3.5、Gemma4 | 对 `[tokens, heads, head_dim]` 的最后一维做 norm，d = 128/256/512；可以和 K3 融合成 `qk_norm + rope`，少读写一次 |
| K3 | **RoPE 泛化** | Qwen3.5、Gemma4 | 三种模式：`rotary_dim < head_dim`（前缀部分旋转，Qwen3.5）、proportional（Gemma 全局层，部分频率为 0）、每种层类型各一套 cos/sin 表（Gemma 两个 theta）。纯文本 mRoPE 先按 1D 处理 |
| K4 | **注意力 head_dim=512** | Gemma4 全局层（3 层算 KV，7 层用） | FA2 只到 256。可选方案：①把自研 Triton `prefill_attn` 扩到 512；②prefill 先用 `torch SDPA` 兜底；③拆成两个 256 维的 QK 点积再相加（V 也拆开） |
| K5 | **滑窗注意力** | Gemma4 | prefill 直接用 FA2 的 `window_size=(511,0)`；decode 的 paged_attention 要加左边界 mask（只读最近 512 个 token 对应的 block）；`scaling=1.0` 通过 softmax_scale 传入 |
| K6 | **GELU-tanh·mul** | Gemma4 | 照着 `silu_and_mul` 改激活函数即可 |
| K7 | **sigmoid 门控乘** | Qwen3.5 全注意力层 | `o *= sigmoid(gate)`；先写成独立的 elementwise kernel，后面可以融合进注意力的 epilogue |
| K8 | **因果深度 conv1d** | Qwen3.5 | prefill：varlen，每条序列从各自的 conv state 起步，kernel=4，后接 SiLU；decode：单步更新 conv state。8192 通道 |
| K9 | **Gated Delta Rule** | Qwen3.5 | 最大的一块。prefill 用 chunk 并行（WY 表示 / chunk=64），decode 单步递推；状态 fp32 `[32,128,128]`；把 q/k 的 L2 norm、g/beta 计算融合进去。engine 环境里**没有 fla / causal-conv1d**，而且服务器出网慢，可以参考 FLA 的 Triton 实现自己写，或者把源码打包传过去 |
| K10 | **RMSNormGated** | Qwen3.5 | `rmsnorm(o)*w*silu(z)`，按 head_v_dim=128 做，权重 fp32 |
| K11 | **logit softcap** | Gemma4 | `30*tanh(x/30)`，可以融合进 lm_head 之后、argmax 之前 |
| K12 | **Gemma 嵌入 / PLE** | Gemma4 | 主嵌入乘 scale；PLE = 大表查表 + 投影 + 256 维 RMSNorm + 合并；层内 `gelu(h@Wg)*ple_i` 的门控。4.4 GiB 的表可以考虑放在 CPU 或 pinned memory 上，每步只拷当前 batch 的行 |

除了 kernel，baseline 还要先做这些框架改造，不然上面的 kernel 接不进来：
- **M1 dtype**：全链路改用 bf16（或者做成可配置），去掉 kernel 里写死的 `tl.float16`
- **M2 模型配置和权重加载**：读 `text_config`；head_dim 从 config 读；按模型配置权重前缀；用 `tie_word_embeddings` 判断是否共享 embedding；Qwen3.5 的 q/gate 交错拆分；Gemma 跳过共享层多余的 k/v 权重
- **M3 按层类型分发**：`layer_types` 决定每层的结构（attention / linear_attention / sliding / full），Gemma4 的 sandwich norm、PLE、layer_scalar 单独写一个层类
- **M4 异构 KV cache**：按层分组建 KV 张量（每组的 head_dim/kv_heads 一致）；Gemma 共享层直接指向生产层的 cache；只有需要 KV 的层占显存，block 预算也按这个算
- **M5 线性注意力状态槽**：Qwen3.5 每条序列分配固定的 recurrent + conv state 槽；scheduler 并发数要把每条序列 48 MiB 算进去；swap 和抢占也要覆盖这些状态

### P1：性能（baseline 正确之后）

| ID | 方向 | 说明 |
|---|---|---|
| K13 | QKV 合并 GEMM | 现在 Q/K/V 是三次 GEMM，`weight.py` 里合并的代码被注释掉了 |
| K14 | decode 注意力利用 GQA | 现在每个 Q 头都重读一遍 KV；GQA 4~8 的模型可以一个 program 处理一组 Q 头，或者换成 FA2 的 `flash_attn_with_kvcache(block_table=...)`（要先验证 block_size=16 能不能用） |
| K15 | 融合 QK-Norm + RoPE + store_kvcache | 少两次 HBM 往返 |
| K16 | 滑窗层环形 KV | Gemma 滑窗层只需要保留 512 个 token，可以省大部分 KV |
| K17 | 采样 | top-k / top-p / temperature，服务场景需要 |
| K18 | CUDA Graph（decode） | 小模型 decode 主要卡在 kernel launch 开销上，TinyLlama 和 Gemma-E2B 会比较明显 |

### P2：多模态（第二阶段）

| ID | kernel | 模型 |
|---|---|---|
| V1 | patch embed（Conv2d/Conv3d，等价于 reshape 后做 GEMM） | 全部 VL |
| V2 | LayerNorm（带 bias） | Qwen3-VL/3.5 视觉塔、SigLIP、Resampler |
| V3 | 非因果 varlen 注意力（d=64/72/80） | 全部视觉塔（FA2 `causal=False` 可以直接用） |
| V4 | 视觉 2D RoPE | Qwen3-VL/3.5、Gemma4 视觉 |
| V5 | 位置编码双线性插值 | Qwen3-VL/3.5（2304 个）、SigLIP（4900 个） |
| V6 | patch merger / pooler | Qwen 系 2×2 merger、Gemma 3×3 pooler |
| V7 | DeepStack 注入（按视觉 token 位置做 scatter-add） | Qwen3-VL |
| V8 | Resampler cross-attention（64 个 query） | MiniCPM-V |
| V9 | clipped linear（截断） | Gemma4 视觉/音频 |
| V10 | 3D mRoPE position id 计算 | Qwen3-VL/3.5 |
| V11 | 音频塔（Conformer：conv、相对位置注意力） | Gemma4 |

---

## 9. 建议顺序

1. **M1 + M2 + K1 + K2** → 跑通 **Qwen3-VL 文本**和 **MiniCPM-V 文本**（两个都是 Qwen3 结构，一套代码）
2. **M3 + M4 + K3 + K4 + K5 + K6 + K11 + K12** → 跑通 **Gemma4 文本**
3. **M5 + K7 + K8 + K9 + K10** → 跑通 **Qwen3.5 文本**（GDN 工作量最大，单独排期）
4. 每个模型都和 transformers（engine 环境里有 5.27）逐层对比 hidden state 和 logits，再对比贪心解码的输出；正确之后再做 P1 性能优化
5. P2 多模态
