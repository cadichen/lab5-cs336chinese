# CS336 中文版：从分词器到语言模型

本仓库记录我完成 CS336 Assignment 1 课程版的过程：从 BPE 分词器、Transformer 和优化器，到语言模型训练、文本生成与受控实验。训练使用 TinyStories 数据和 NVIDIA RTX 3090。

README仅展示大致流程，整个流程各步骤的具体实现方式、效果及问题回答在pdf报告中有更为详细的撰写。在每个小节的report.md中，代码commit的编号可能相较完成版本有所偏前，可以都以最终提交的版本为准。

## 作业完成情况

### M1：BPE 分词器

实现 BPE 的相邻字节对统计、合并、编码与解码，并完成增量版和基础版的对照。中文、emoji 和特殊 token 的编码解码通过测试。[实验报告](templates/m1_report.md)

主要代码：[naive.py](tokenizer_lab_code/naive.py)、[incremental.py](tokenizer_lab_code/incremental.py)、[tokenizer.py](tokenizer_lab_code/tokenizer.py)。

### M2：Transformer 模型

实现线性层、Embedding、RMSNorm、SwiGLU、RoPE、因果自注意力、Transformer Block 和语言模型前向计算；测试覆盖数值结果、因果性与梯度。[实验报告](templates/m2_report.md)

主要代码：[layers.py](transformer_lab_code/layers.py)、[attention.py](transformer_lab_code/attention.py)、[model.py](transformer_lab_code/model.py)。

### M3：优化器与训练工具

实现数值稳定的交叉熵、AdamW、warmup + cosine 学习率调度和全局梯度裁剪，并通过手算及 toy 优化实验验证。[实验报告](templates/m3_report.md)

主要代码：[losses.py](training_lab_code/losses.py)、[optimizer.py](training_lab_code/optimizer.py)。

### M4：训练与生成

实现数据采样、训练一步、验证汇总及自回归采样，并使用课程框架的 checkpoint 设施验证恢复训练。RTX 3090 上的 TinyStories pilot 训练 500 步，验证 loss 为 **2.8007**，perplexity 为 **16.4566**。训练流程见 [M4 报告](templates/m4_report.md)；该报告保留了早期 CPU demo 记录，云端 pilot 的上述结果来自实际训练记录。

主要代码：[data.py](training_lab_code/data.py)、[student.py](training_lab_code/student.py)、[sampling.py](generation_lab_code/sampling.py)。

### M5：优化与对比实验

在固定数据、tokenizer 和验证协议的条件下，比较 RoPE、学习率与 warmup、micro-batch、FFN、归一化、权重共享及模型宽度/深度，进行了多组消融实验。已测试的最佳验证质量来自 Deep-Narrow SiLU 模型：10,000 步后 loss **1.6313**、perplexity **5.1107**。完整结果、局限与生成样本见 [M5 报告](templates/m5_report.md)，实验配置位于 [configs/](configs/)。

## 验证与产物

仓库官方累计代码检查 `uv run python -m lab_tools.check m5` 的结果为 **91 passed**，覆盖 M1–M5 的必做代码及前序阶段回归。

实验在并行智算云平台上用RTX3090显卡运行，大部分实验指标、曲线和生成文本已保存；部分云端 checkpoint 未保存在仓库中，因此 M4/M5 的正式提交产物检查尚未全部通过。代码接口与题目对应关系见 [PDF 接口对照表](docs/pdf_interfaces.md)。

## 来源

基于 Stanford CS336 的 [assignment1-basics](https://github.com/stanford-cs336/assignment1-basics) 中文教学改编。原始许可证见 [LICENSE](LICENSE)。
