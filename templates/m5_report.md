# M5 优化研究报告：优化日程、训练效率与结构容量消融

## 实现与版本

- 姓名/学号：陈楷迪 525033910015
- 代码 commit：`ffd1fa3 Complete M4 training and generation`
- 运行平台：并行智算云，NVIDIA GeForce RTX 3090（24 GB 显存），CUDA 13.0，PyTorch `2.11.0+cu130`。
- M1–M4 默认实现保持不变；所有 M5 实验均通过显式配置开关或训练超参数完成，不修改默认模型行为。

## 实验设计与统一设置

研究问题包括：(1) 在 TinyStories 10K 数据和上下文长度 256 的条件下，哪一个峰值学习率与学习率下限在当前测试点中效果最好？(2) 在较高学习率下，warmup、训练 token 预算与梯度累积如何影响收敛和吞吐？(3) RoPE、RMSNorm、FFN 门控、权重共享和宽度/深度分配对质量—效率权衡有何影响？

假设：更大的峰值学习率可能加快收敛，但过大时会损害最终质量；warmup 会使较高学习率下的早期更新更稳定。另假设 RoPE 为 self-attention 提供相对位置信息，因此保留 RoPE 的模型在相同训练 token 数后应取得更低的验证 loss 和 perplexity。

比较方式采用**相同训练 token 数**。baseline 使用 `configs/m5_baseline.json`，candidate 使用 `configs/m5_no_rope.json`。两次运行均使用同一数据与 tokenizer、相同模型宽度/深度、batch size 8、梯度累积 4、FP32、seed 42、学习率日程、验证协议和 5,000 步训练。每步的有效 batch size 为 `8 × 4 = 32`，每步处理 `32 × 256 = 8,192` token；两次运行均处理 40,960,000 token。

唯一改变为：baseline 的 `use_rope=true`，candidate 的 `use_rope=false`。RoPE 不引入可训练参数，因此两个模型的参数量相同，均为 8,333,568。

## 实验一：RoPE 位置编码的正式对照

验证使用相同的验证集前部窗口：64 个 batch、每 batch 8 条序列、每条序列 256 token，共 131,072 个验证 token。

| 运行 | 改动 | 参数量 | 训练 tokens | 时间 | 验证 loss | perplexity | 吞吐 | 峰值显存 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| baseline | 保留 RoPE | 8,333,568 | 40,960,000 | 635.27 s | **1.8535** | **6.3823** | 64,476 tok/s | 743,322,624 B |
| candidate | 关闭 RoPE | 8,333,568 | 40,960,000 | 568.00 s | 1.9996 | 7.3859 | **72,113 tok/s** | 744,780,800 B |

No-RoPE 的验证 loss 比 baseline 高 `0.1460`（相对 baseline 高约 7.9%），perplexity 高 `1.0036`（约 15.7%）。它训练时间少约 67.27 秒、吞吐高约 11.8%，但峰值 CUDA allocated memory 基本相同（差约 1.4 MiB）。

两条曲线分别以训练 token 数与 wall-clock time 为横轴生成：

![以 token 数为横轴的验证曲线](curve.svg)

![以时间为横轴的验证曲线](time_curve.svg)

本次没有计入失败或提前停止的试跑。

## 实验二：学习率与 warmup

学习率扫描固定模型结构（含 RoPE 与 RMSNorm）、FP32、seed 42、batch size 8、梯度累积 4、训练 5,000 步（40,960,000 token）、余弦日程、`min_lr=0.0001` 和 100 步 warmup；唯一改变为 `max_lr`。所有运行参数量均为 8,333,568，峰值 CUDA allocated memory 均为 743,322,624 B。

| max_lr | 验证 loss | perplexity | 时间 | 吞吐 |
|---:|---:|---:|---:|---:|
| 0.001 | 1.853526 | 6.382286 | 635.27 s | 64,476 tok/s |
| 0.002 | 1.782614 | 5.945377 | **631.92 s** | **64,818 tok/s** |
| **0.005** | **1.757354** | **5.797075** | 644.45 s | 63,558 tok/s |
| 0.1 | 3.812253 | 45.252291 | 637.60 s | 64,241 tok/s |

在已测试点中，`max_lr=0.005` 最好：相对 `0.001`，验证 loss 降低约 5.2%，perplexity 降低约 9.2%。`0.002` 已有改善；继续提高到 `0.005` 仍然提升。`0.1` 虽未产生 NaN/Inf，但最终 loss 为 3.8123、perplexity 为 45.25，表明过大的更新没有有效收敛。它的时间、吞吐和显存没有带来对应收益。该扫描说明存在有效范围，但只测试了四个离散点，不能据此断言 `0.005` 是全局最优。

学习率扫描曲线保存为 `var/m5_lr_sweep_submission/curve.svg` 和 `var/m5_lr_sweep_submission/time_curve.svg`。

为隔离 warmup 的作用，以当前最佳 `max_lr=0.005` 为基准，仅将 `warmup_steps` 从 100 改为 0；其余模型、数据、seed、token 数、余弦日程和验证协议均不变。

| 设置 | 验证 loss | perplexity | 时间 | 吞吐 | 峰值显存 |
|---|---:|---:|---:|---:|---:|
| LR=0.005，warmup=100 | **1.757354** | **5.797075** | 644.45 s | 63,558 tok/s | 743,322,624 B |
| LR=0.005，warmup=0 | 1.990237 | 7.317265 | **625.73 s** | **65,460 tok/s** | 743,322,624 B |

去除 warmup 只节省约 2.9% 的时间，却使验证 loss 增加约 13.3%、perplexity 增加约 26.2%。这支持 warmup 的作用：在训练开始阶段避免直接以 0.005 做过大的参数更新，从而达到更好的最终解。对应曲线保存为 `var/m5_warmup_submission/curve.svg` 和 `var/m5_warmup_submission/time_curve.svg`。

### 2.1 训练 token 预算与最低学习率

在后续实验中采用 `max_lr=0.005`、100 步 warmup、SiLU 和 micro-batch 32 的较优配置。将训练及余弦日程从 5,000 步同时延长至 10,000 步，训练 token 从 40,960,000 增至 81,920,000；其余设置不变。10,000 步版本的验证 loss 从 5,000 步的 1.738041 降至 1.641661，说明前一训练预算尚未完全饱和。末尾 9,900 到 10,000 步只从 1.6423 降至 1.6417，表明改善已进入边际递减区间。

为测试余弦退火末端是否过低，在 10,000 步日程中仅将 `min_lr` 从 0.0001 提高到 0.0005：

| 设置 | 验证 loss | perplexity | 时间 | 吞吐 | 峰值显存 |
|---|---:|---:|---:|---:|---:|
| 10k steps，`min_lr=0.0001` | **1.641661** | **5.163740** | 678.50 s | 120,737 tok/s | 2,404,937,216 B |
| 10k steps，`min_lr=0.0005` | 1.646826 | 5.190478 | **675.59 s** | **121,256 tok/s** | 2,404,937,216 B |

较高下限只带来约 0.4% 的时间差，却使 loss 增加约 0.31%、perplexity 增加约 0.52%。因此，若延长训练日程，保留 `max_lr=0.005` 和 `min_lr=0.0001` 比提高最低学习率更合适。

## 实验三：Micro-batch 与梯度累积

为隔离 micro-batch 的影响，以 `max_lr=0.005` 的 5,000 步 SwiGLU 模型为基准，保持有效 batch size 为 32 和每步 8,192 token 不变，仅将 `batch_size=8, gradient_accumulation=4` 改为 `batch_size=32, gradient_accumulation=1`。

| 设置 | 验证 loss | perplexity | 时间 | 吞吐 | 峰值显存 |
|---|---:|---:|---:|---:|---:|
| micro-batch 8，累积 4 | **1.757354** | **5.797075** | 644.45 s | 63,558 tok/s | **743,322,624 B** |
| micro-batch 32，累积 1 | 1.758736 | 5.805097 | **346.37 s** | **118,256 tok/s** | 2,463,952,384 B |

两者质量差异仅约 0.08% loss，却因减少四次梯度累积的前反向调度，使训练时间减少约 46%、吞吐提高约 1.86 倍。显存增加到约 2.46 GB，但仍远低于 RTX 3090 的 24 GB。因此，在本硬件与模型规模下，优先使用可容纳的较大 micro-batch 比小 micro-batch 加累积更高效。对应曲线保存为 `var/m5_microbatch_submission/curve.svg` 和 `var/m5_microbatch_submission/time_curve.svg`。

## 实验四：FFN 门控——SwiGLU 与 SiLU

为比较门控本身而非单纯扩大 FFN 宽度，本实验采用近似参数量匹配的设置。SwiGLU 每层 FFN 有三次线性投影，参数量约为 `3 × D × d_ff`；普通 SiLU FFN 有两次线性投影，参数量约为 `2 × D × d_ff`。因此以原 SwiGLU 的 `d_ff=704` 对比 SiLU 的 `d_ff=1024`：`3 × 704` 与 `2 × 1024` 接近。

两组均使用当前较优的训练配置：RoPE、RMSNorm、FP32、`max_lr=0.005`、100 步 warmup、micro-batch 32、梯度累积 1、seed 42，以及相同的 5,000 步（40,960,000 token）与验证协议。唯一的结构性改动是 `ffn_type` 和用于近似参数量匹配的 `d_ff`。

| 运行 | FFN 配置 | 参数量 | 时间 | 验证 loss | perplexity | 吞吐 | 峰值显存 |
|---|---|---:|---:|---:|---:|---:|---:|
| SwiGLU | `swiglu`, `d_ff=704` | 8,333,568 | 346.37 s | 1.758736 | 5.805097 | 118,256 tok/s | 2,463,952,384 B |
| SiLU | `silu`, `d_ff=1024` | 8,268,032 | **336.43 s** | **1.738041** | **5.686193** | **121,748 tok/s** | **2,404,937,216 B** |

SiLU 的参数量仅少 65,536（约 0.8%），但验证 loss 低 `0.020695`（约 1.18%），perplexity 低约 2.05%，训练时间少约 2.9%，吞吐高约 3.0%，峰值 CUDA allocated memory 也略低约 2.4%。所以在本 TinyStories 小模型、固定 token 预算和该随机种子下，门控没有体现出抵消额外计算成本的收益；参数量近似匹配的 SiLU 反而是当前最佳结果。对应曲线保存为 `var/m5_silu_submission/curve.svg` 和 `var/m5_silu_submission/time_curve.svg`。由于只测了一个 seed，约 1% 的质量差异仍应视为初步证据，而非对所有规模或数据集的普遍结论。

## 实验五：输入输出权重共享

以 10,000 步 SiLU 模型为基础，仅将 `tie_embeddings` 从 `false` 改为 `true`。输入 embedding 和 LM head 均为 `vocab_size × d_model = 10,000 × 256`，共享后理论上少 2,560,000 个参数；模型参数量从约 8.27M 降至约 5.71M。

| 设置 | 训练 tokens | 验证 loss | perplexity | 时间 | 吞吐 | 峰值显存 |
|---|---:|---:|---:|---:|---:|---:|
| 不共享 | 81,920,000 | **1.641661** | **5.163740** | 678.50 s | 120,737 tok/s | 2,404,937,216 B |
| 共享 embedding / LM head | 81,920,000 | 1.777242 | 5.913523 | **661.47 s** | **123,845 tok/s** | **2,373,234,176 B** |

共享减少约 31% 的参数量，但 loss 增加约 8.3%、perplexity 增加约 14.5%；训练仅快约 2.6%，显存仅低约 1.3%。故它是明确的参数压缩手段，而不是本实验中质量或速度优先的选择。该比较同时改变了输出层独立参数与其初始化自由度，结论应解释为容量—压缩权衡，而非单纯计算优化。

## 实验六：宽度与深度的容量分配

为在近似相同总参数量下比较模型形状，采用 SiLU、RoPE、RMSNorm、micro-batch 32、`max_lr=0.005`、`min_lr=0.0001`、100 步 warmup 和 10,000 步训练。`320×2` 的 `d_ff=816`，`224×6` 的 `d_ff=960`，使三组均约为 8.27M 参数；每组都处理 81,920,000 个训练 token。

| 模型形状 | 参数量 | 验证 loss | perplexity | 时间 | 吞吐 | 峰值显存 |
|---|---:|---:|---:|---:|---:|---:|
| 更宽更浅：`d_model=320, layers=2` | 8.265M | 1.761216 | 5.819512 | **482.88 s** | **169,650 tok/s** | **1,772 MB** |
| 均衡：`d_model=256, layers=4` | 8.268M | 1.641661 | 5.163740 | 678.50 s | 120,737 tok/s | 2,405 MB |
| 更窄更深：`d_model=224, layers=6` | 8.268M | **1.631333** | **5.110681** | 885.14 s | 92,551 tok/s | 2,943 MB |

在近似相同参数量与 token 预算下，增加层数带来约 0.63% 的 loss 改善和约 1.03% 的 perplexity 改善，但时间增加约 30.5%、吞吐降低约 23.4%、显存增加约 22.4%。反之，宽而浅的模型吞吐提高约 40.5%，却使 loss 增加约 7.3%。因此 `224×6` 是本实验的质量最优模型，`320×2` 是速度最优模型，`256×4` 提供较均衡的折中。对应曲线保存为 `var/m5_width_depth_submission/curve.svg` 和 `var/m5_width_depth_submission/time_curve.svg`。

## 实验七：生成文本的定性比较

两个 checkpoint 均使用同一设置生成：prompt 为 `Once upon a time`，最多 128 个新 token，`temperature=1.0`、`top_p=0.9`、`seed=42`。

baseline 的开头为：

> Once upon a time, there was a big, ugly cat. The cat liked to chase so much. One day, the cat saw a swing.

它具备人物、事件和对话，但也重复使用 `cat`，并有 “I am mean and mean cat” 等不自然表达。

No-RoPE candidate 的开头为：

> Once upon a time, there was a big playground in a quiet town. In this valley, there was a fun idea!

它仍能围绕小镇、动物和游戏建立主题，但重复更突出，例如 “many other games and games” 和 “playing, while ... while ...”；后半段的主谓一致与事件衔接也较弱。两次生成均完整保存在 `var/m5_baseline_sample.json` 和 `var/m5_candidate_sample.json`，未挑选性隐藏较差的文本。

学习率 `0.005` 的模型在相同 prompt、采样参数和 seed 下生成了以“big motorcycle”为中心的故事。文本可建立角色与事件，但仍有 “It was a very careful boat”“The motorcycle liked to walk” 等常识不一致，以及重复使用 “the girl” 的问题。因此，`0.005` 的验证指标最好并不意味着单一 128-token 样例在所有语义细节上都最好；生成质量仅作定性补充，主要结论仍基于固定验证集 loss/perplexity。

本地还保存了以下生成样本。它们都以 `Once upon a time` 为 prompt，使用 `temperature=1.0`、`top_p=0.9`、`seed=42`，最多生成 128 个新 token，checkpoint 均为第 5,000 步；达到长度限制时句子可能被截断。

| 实验 | 生成内容与观察 | 完整样本 |
|---|---|---|
| RoPE baseline | 一只猫看到秋千，能引出事件和对话，但 `cat` 重复较多。 | `var/m5_baseline_sample.json` |
| No-RoPE | 安静小镇的游乐场与动物聚会，出现 “games and games” 等重复。 | `var/m5_candidate_sample.json` |
| `max_lr=0.002` | 小狗 Max 和女孩 Lily 去公园，故事具有角色和场景，但随后出现另一只同名的狗。 | `var/m5_lr2_sample.json` |
| `max_lr=0.005` | 一辆帮助人们的摩托车被称为 “a very careful boat”，存在实体和常识不一致。 | `var/m5_lr5_sample.json` |
| No-RMSNorm | 农场里的 Lucy 向朋友求助，但出现把“小房子”交给男孩等关系不清的描述。 | `var/m5_no_norm_sample.json` |
| SiLU | 花园里的石头和小鸭玩耍，具有开头、事件与结尾，仍有重复和关系突兀。 | `var/m5_silu_sample.json` |

这些例子展示模型能够形成简单故事，也展示了重复、指代和逻辑上的局限。由于每组只有一个 prompt 和一次采样，不能用单个样本判断哪个模型整体更好；质量结论仍以固定验证集上的 loss 与 perplexity 为主。

### 完整生成文本

以下文本原样摘自本地样本；个别故事在达到 128 个新 token 上限时截断。

**RoPE baseline**

> Once upon a time, there was a big, ugly cat. The cat liked to chase so much. One day, the cat saw a swing. The swing was not broken. The cat wanted to play with the dog.
>
> The cat tried to pick up the swing, but it was too heavy. The cat started to move. The cat was sad. The cat saw the ugly cat. The cat said, "Why are you sad, big cat?"
>
> The cat did not know what to do. The cat was not a good friend. The cat said, "I am mean and mean cat. Please give me your ball." The cat was surprised

**No-RoPE**

> Once upon a time, there was a big playground in a quiet town. In this valley, there was a fun idea! On the other houses, there were many other games and games. They wanted to celebrate and see each other very fast. 
>
> In the lively valley, there were many friends. They all loved playing and having fun. The other animals on the great time, while they were playing, while the sun started to set, the birds were singing and playing hide. They were so happy.
>
> When the valley were finished, the wise old owl and all the animals shared their time together. They all smiled and knew that sharing the lake was

**学习率 0.002**

> Once upon a time, there was a big, friendly dog named Max. Max liked to play with his best friend, a little girl named Lily. Lily and Max loved to play together.
>
> One day, Lily went to the park with her family. She saw a big tree and wanted to climb it. Max ran very fast, but Lily was scared. She thought she would be as big as her friend. But when she looked at the top, she saw that it was not a top. It was a fun cat. The cat could talk!
>
> The next day, Lily and Max met another dog named Max. Max said, "Hello, little

**学习率 0.005**

> Once upon a time, there was a big motorcycle. The motorcycle was very dependable. It liked to help people and keep the town safe. Everyone in the town loved to sit in the sun.
>
> One day, the motorcycle wanted to go on a ride. It was a very careful boat. The motorcycle liked to walk and make people ride on the motorcycle. It went fast and felt safe and happy.
>
> One day, the motorcycle saw a small girl. The girl was trying to get the seat for a ride. The girl wanted to help the girl. So, she asked the girl, "Can you ride the seat?" The girl said, "Yes

**No-RMSNorm**

> Once upon a time, there was a big farm. On the farm, there were many animals. One day, a small girl named Lucy wanted to play with her toys. But she was too small to find her friend, the small boy, the ball.
>
> Lucy asked her friend, "Can you help me, please?" The small boy said, "Yes, I can help you, Lucy." Lucy came to the small girl and the ball. She gave the small house to the small boy. The big sister was happy to see Lucy and the small boy. They played with the big red ball together.
>
> After a while, the small boy was

**SiLU**

> Once upon a time, there was a big stone. The stone lived in a garden with many other flowers. The flowers liked the stone. One day, the stone met a new friend. The new friend was a little duck.
>
> The little duck and the other animals played near the stone. They had fun. But, something unexpected happened. The stone started to move! The stone was very surprised. The stone told the new animal to come out and play.
>
> The animals were surprised. They thought the stone was funny too. They were having fun. But the new friend was not happy. In the end, they all played together in the garden.


## 实验八：数值精度与 RMSNorm

以下两组为基于同一 FP32 baseline 的补充对照。它们与主 RoPE 对照分别保存曲线和产物，不混入本清单的 baseline/candidate runs；每组仍固定数据/tokenizer、seed 42、训练 token 数、学习率日程、batch、梯度累积与验证窗口。

### 8.1 BF16 autocast

`configs/m5_bf16.json` 仅将 `precision` 从 `fp32` 改为 `bf16`。实现中参数、梯度以及 AdamW 的 `m/v` 状态仍保持 FP32，BF16 仅用于 autocast 覆盖的前向/反向计算，loss 仍以 FP32 计算。

| 运行 | 参数量 | 时间 | 验证 loss | perplexity | 吞吐 | 峰值显存 |
|---|---:|---:|---:|---:|---:|---:|
| FP32 baseline | 8,333,568 | **635.27 s** | **1.853526** | **6.382286** | **64,476 tok/s** | 743,322,624 B |
| BF16 autocast | 8,333,568 | 711.70 s | 1.853555 | 6.382466 | 57,552 tok/s | **689,107,968 B** |

BF16 的 loss 差为 `0.000028`，数值质量几乎相同；峰值 CUDA allocated memory 降低约 7.3%。但总时间增加约 12.0%、吞吐下降约 10.7%。在该 RTX 3090、微 batch 为 8 且使用自定义 `einsum` 算子的实现中，autocast 的类型转换和 kernel 调度开销可能超过 BF16 的计算加速收益。因此 BF16 对当前配置是节省显存的选择，而不是速度优化。

### 8.2 移除 RMSNorm

`configs/m5_no_norm.json` 仅将 `model.use_norm` 从 `true` 改为 `false`；先以相同 5,000 步日程完成 500 步试跑，loss 稳定下降且无 NaN/Inf 后，再完成正式运行。关闭 RMSNorm 会移除每个 block 的两个 RMSNorm 和最终 RMSNorm，共少 2,304 个可训练参数。

| 运行 | 参数量 | 时间 | 验证 loss | perplexity | 吞吐 | 峰值显存 |
|---|---:|---:|---:|---:|---:|---:|
| RMSNorm baseline | 8,333,568 | 635.27 s | **1.853526** | **6.382286** | 64,476 tok/s | 743,322,624 B |
| No-RMSNorm | 8,331,264 | **573.66 s** | 1.870605 | 6.492220 | **71,402 tok/s** | **705,496,064 B** |

No-RMSNorm 的验证 loss 增加 `0.017078`（约 0.9%），perplexity 增加约 1.7%；但训练时间减少约 9.7%、吞吐提高约 10.7%、峰值显存降低约 5.1%。其生成仍能形成农场、人物和求助事件等故事结构，但有 “She gave the small house to the small boy” 一类实体关系不自然的句子。这个结果表明 RMSNorm 在当前规模下带来小幅质量优势，而取消它带来可观的效率收益；由于仅一个 seed，不能将小的 loss 差异视为统计上确定的结论。

## 实验九：Pre-Norm 与 Post-Norm

默认模型为 Pre-Norm，其每个子层采用 \(x + F(\mathrm{RMSNorm}(x))\) 的残差形式。为测试归一化位置的影响，新增 `norm_style` 配置项，并实现标准 Post-Norm：\(\mathrm{RMSNorm}(x + F(x))\)。Post-Norm 的每个 block 已在两段残差后归一化，因此没有额外末端 RMSNorm；相较 Pre-Norm 少 256 个 RMSNorm 缩放参数（约 0.003%，可忽略）。

除 `norm_style`、峰值学习率外，实验均使用 SiLU `d_ff=1024`、RoPE、`d_model=256`、4 层、micro-batch 32、无梯度累积、100 步 warmup、`min_lr=0.0001`、seed 42 和 10,000 步（81,920,000 token）。

| 归一化形式 | max_lr | 验证 loss | perplexity | 时间 | 吞吐 | 峰值显存 |
|---|---:|---:|---:|---:|---:|---:|
| Pre-Norm | 0.005 | **1.641661** | **5.163740** | 678.50 s | 120,737 tok/s | 2,404,937,216 B |
| Post-Norm | 0.005 | 5.789518 | 326.855478 | **667.94 s** | **122,647 tok/s** | 2,388,124,160 B |
| Post-Norm | 0.001 | 1.735231 | 5.670239 | 670.23 s | 122,228 tok/s | 2,388,124,160 B |

在沿用 Pre-Norm 的 `max_lr=0.005` 时，Post-Norm 的 loss 停在 5.79，说明该训练配方无法有效优化 Post-Norm。仅将峰值学习率降至 `0.001` 后，Post-Norm 恢复正常收敛，loss 降至 1.7352、perplexity 降至 5.67。因而该实验支持的结论是：Post-Norm 不是不能训练，而是对学习率更敏感；在当前已测试配置下，调低学习率后仍略逊于 Pre-Norm 的 1.6417 loss。两组 Post-Norm 运行分别保存在 `var/m5_postnorm` 与 `var/m5_postnorm_lr001`；Pre-Norm/收敛的 Post-Norm 曲线已保存为 `var/m5_normstyle_submission/curve.svg` 和 `time_curve.svg`。

## 总结与局限

证据支持原假设：在本数据、模型规模、训练量和单一随机种子下，`max_lr=0.005` 配合 100 步 warmup、`min_lr=0.0001` 是已测试设置中较好的日程；训练预算从 5,000 延长至 10,000 步仍可提升质量，但末端已进入边际递减区间。RoPE 带来更低的验证 loss/perplexity，并改善了观察到的生成连贯性；No-RoPE 的吞吐收益不足以抵消质量下降。参数量近似匹配的 SiLU 在本次门控对比中同时取得略低的 loss 与略高的吞吐，因此当前小模型配置下不需要为 SwiGLU 的门控额外付出计算成本。对于训练效率，增大 micro-batch 并去除梯度累积提供了最明显的吞吐提升。对于结构容量，`224×6` 的质量最佳，`320×2` 的速度最佳；权重共享则适合减参但有较明显质量代价。Post-Norm 可以通过降低学习率恢复收敛，但与当前 Pre-Norm 配方相比更敏感且未获得更低的验证 loss。

局限是所有对照只使用了一个随机种子，差异可能包含初始化与数据采样的偶然性；TinyStories 的短文本分布也不能直接推广到长上下文任务。此外，验证 loss 是同一 tokenizer 下的 token-level 指标，不能据此评价其他 tokenizer 的模型。宽度/深度实验虽然严格近似匹配参数量，但 FFN 宽度也随之改变，因此反映的是整体形状的容量分配，而非纯粹的层数效应。BF16 的 wall-clock time 还包含验证、保存和数据读取，不能把它解释为纯矩阵乘法性能。

若继续实验，最有价值的是为质量差异较小的 SiLU/SwiGLU、不同最低学习率和宽度/深度配置增加第二个 seed；这比继续堆叠新的单次消融更能确认结论的稳定性。
