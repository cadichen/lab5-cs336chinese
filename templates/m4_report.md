# M4 实验报告：训练、恢复与生成

## 实现与版本

- 姓名/学号：陈楷迪 525033910015
- 代码 commit：待 M4 代码提交后补充。
- 本阶段实现 `get_batch`、梯度累积训练一步、按 token 加权的验证损失，以及 last-token / temperature / top-p 采样。
- 阶段检查：`uv run python -m lab_tools.check m4`，结果为 **86 passed**。

## 正确性

### 下一 token 目标

给定 token 数组 `data=[0,1,2,3,...]`、起点 `s=0`、上下文长度 `T=3`，输入和目标分别为：

```text
x = [0, 1, 2]
y = [1, 2, 3]
```

即目标相对输入右移一个 token。`get_batch` 将多个这样的窗口堆叠为 `[B,T]` 的 `torch.long` 张量。

### 固定 batch 过拟合与恢复

`lab_tools.verify_training` 在 CPU demo 数据上进行 100 次固定 batch 更新，loss 从 `5.7064099` 降至 `0.0005095`，说明反向传播、优化器和数据窗口能够共同工作。

连续训练与“训练 3 步→保存→恢复→再训练 3 步”的各步 loss 完全一致，最大绝对差为 `0.0`。恢复的状态包括模型参数、AdamW 的 `t/m/v` 状态、迭代步数和随机数状态。

阶段测试还验证了：两个 microbatch 的梯度累积更新与合并为一次大 batch 的更新一致；验证损失按 token 数加权，避免较小的最后一个 batch 被赋予过大权重。

一次实际排错是把整个 `model` 传给 `clip_gradients`，导致其无法迭代参数并报 `TypeError`。改为传入 `model.parameters()` 后，梯度累积一致性测试通过。另将非有限 loss 检查放到每个 microbatch 的 `backward()` 之前，避免 NaN/Inf 梯度进入累积和参数更新。

## CPU demo 短训练

本次是连通性验证，不是课程正式数据实验。数据目录为 `var/demo_data`，其 manifest 数据身份为：

```text
9c3955c62fe3e0b95e0da87154dbab9922b2b6479fb085e17d1f193ca50d3447
```

使用 `configs/debug.json`：2 层 Transformer、`d_model=64`、4 个注意力头、`d_ff=192`、上下文长度 32；CPU FP32；batch size 4、梯度累积 1；共 40 步、5,120 tokens。学习率从 `0.001` warmup/余弦衰减至约 `0.0001`。

训练耗时约 2.74 秒，吞吐约 1,872 tokens/s。第 10 步验证 loss 为 `5.2885`，第 40 步为 `4.6478`，对应 perplexity 为 `104.35`。曲线如下：

![CPU demo 训练曲线](../var/m4_debug_curve.svg)

本报告不将该 demo 结果视为正式 TinyStories 训练结果。按原 PDF 的流程，后续应先在完整 TinyStories 训练集上训练 10K BPE tokenizer，再用该 tokenizer 将 TinyStories 的训练/开发文本编码为 `uint16` token 数组，构建本框架所需的 `train.npy`、`valid.npy`、`tokenizer.json` 与 `manifest.json` 数据目录。随后补跑 `configs/m4_pilot.json`、正式生成与提交清单。

## 生成

使用 checkpoint `var/m4_debug/last.pt`，prompt 为 `Once upon a time`，`seed=42`、`temperature=1.0`、`top_p=0.9`，最多生成 64 个 token；记录位于 `var/m4_debug_sample.json`。由于 demo 语料很小且只训练 40 步，生成结果中有大量无意义字节，这是预期现象，不代表正式模型质量。

生成时仅取 logits 的最后一个时间位置 `[B,T,V] -> [B,V]` 预测下一个 token。temperature 为 0 时走贪心 argmax；非零时先缩放 logits 并 softmax。top-p 保留累计概率首次达到阈值的最短前缀并重新归一化。若指定 `eos_id`，生成到 EOS 即停止；过长 prompt 只保留最近 `context_length` 个 token。

## 流程理解

每次参数更新先清零梯度；对每个 microbatch 计算 loss，并除以 microbatch 数后反向传播；所有梯度累积后进行全局范数裁剪，最后执行一次 AdamW 更新。这样有效 batch size 为 `batch_size × gradient_accumulation`，但只发生一次参数更新。

本阶段验证的关键不变量是：完整恢复后，在相同数据、配置和随机状态下，后续训练应与不中断训练的参数和 loss 一致；验证结果的最大绝对差为 0，满足该不变量。
