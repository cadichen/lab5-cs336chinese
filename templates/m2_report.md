# M2 报告：Transformer 前向计算

- 姓名/学号：陈楷迪 525033910015
- 代码 commits：`de53ed8`（M2 架构完成），`e9fa0c9`（改为 PDF 风格的 `einops.einsum` 表达）
- 验收：`uv run python -m lab_tools.check m2`，结果 **68 passed**（包括 M1 回归、M2 数值快照、因果性与梯度检查）。

## 张量形状

记 batch 为 `B`、序列长度为 `T`、词表大小为 `V`、模型宽度为 `D`、头数为 `H`、单头宽度为 `Dh=D/H`、FFN 宽度为 `F`。

| 环节 | 输入形状 | 输出形状 | 哪个维度的含义发生变化 |
|---|---|---|---|
| Embedding | token IDs `[B,T]` | hidden states `[B,T,D]` | 每个整数 ID 查表得到一个 `D` 维向量。 |
| Q/K/V 投影与拆头 | `[B,T,D]` | 每个 Q/K/V 为 `[B,H,T,Dh]` | 先保持 `D` 的线性投影，再将特征维拆为 `H×Dh`；各头并行。 |
| attention 分数和 softmax | Q/K：`[B,H,T,Dh]` | scores / weights：`[B,H,T,T]` | 最后一维从特征 `Dh` 变为 key 位置；softmax 沿 key 维（最后一维）归一化。 |
| 对 V 加权、合头、输出投影 | weights `[B,H,T,T]`，V `[B,H,T,Dh]` | `[B,T,D]` | 加权后保留 query 位置与单头特征；合头将 `H×Dh` 拼回 `D`，输出投影仍为 `D`。 |
| FFN（SwiGLU） | `[B,T,D]` | `[B,T,D]` | `w1/w3` 将 `D` 扩张到 `F`，逐元素门控后 `w2` 投影回 `D`。 |
| LM head | `[B,T,D]` | logits `[B,T,V]` | 每个位置的 hidden state 被投影为整个词表的未归一化分数。 |

线性层、attention 的 `QKᵀ` 与加权 `V`，以及 LM head 均使用 `einops.einsum`。例如 LM head 为：

```python
einsum(h, self.lm_head.weight,
       "... seq d_model, vocab d_model -> ... seq vocab")
```

该形式直接对应权重布局 `[vocab, d_model]`，并保留 batch 等任意前导维度。

## 理解与验证

`nn.Parameter` 将可学习张量注册到模块中，因此它会出现在 `parameters()` 与优化器参数列表中。RoPE 的 sin/cos 表不是可学习参数，而是用 `register_buffer` 保存：它随模型迁移设备，但不被优化器更新；这里设置 `persistent=False`，因为缓存可以由配置重建。`nn.ModuleList` 注册每一个 Transformer block，使得参数遍历、设备迁移和 `state_dict()` 都能访问所有层；普通 Python list 做不到这一点。

因果 mask 的对角线必须为 True：位置 `i` 可以使用自己及之前的 token 表示来预测下一个 token，但不能读取 `j>i` 的未来输入。屏蔽项在 softmax 前置为 `-inf`，于是它们的概率为零。softmax 沿 key 维归一化，是因为每个 query 位置要在所有可见 key 位置之间分配注意力权重。

每个 Transformer block 使用两段 pre-norm 残差：

```text
y = x + Attention(RMSNorm1(x))
z = y + FFN(RMSNorm2(y))
```

最终模型返回 logits 而非概率：训练阶段的交叉熵需要稳定地直接接收 logits，生成阶段则可按 temperature、top-p 等策略再转换为分布。若在模型末尾固定 softmax，会限制这些后续操作并增加数值不稳定性风险。

验收中的因果性测试会修改未来 token，检查此前位置的输出不变；梯度测试确认所有可学习参数均获得有限梯度。M2 验收完整通过，覆盖该检查以及掩码方向、RoPE 位置 0 与范数、模型数值快照。

## 资源

以下采用默认配置：`V=10000`、`D=256`、`L=4`、`H=8`、`Dh=32`、`F=704`，输入输出 embedding 不共享。完整模型参数量为：

```text
2VD + L(4D² + 3DF + 2D) + D
= 2×10000×256 + 4×(4×256² + 3×256×704 + 2×256) + 256
= 8,333,568
```

一个 block 的投影权重包括 Q/K/V/O 四个 `D×D` 矩阵、SwiGLU 的三个矩阵（合计 `3DF` 参数），以及两个 RMSNorm 的 `2D` 个增益参数。最终 RMSNorm 另有 `D` 个增益参数。

将每个线性计算视作矩阵乘法，`[m,n] @ [n,p]` 约为 `2mnp` FLOPs：

| 计算 | 每个头/合并后的矩阵形状 | FLOPs |
|---|---|---:|
| Q、K、V 投影 | 每个为 `[BT,D] @ [D,D]` | 每个 `2BTD²`；合计 `6BTD²` |
| attention 分数 `QKᵀ` | 每头 `[T,Dh] @ [Dh,T]` | 合计 `2BT²D` |
| attention 权重乘 V | 每头 `[T,T] @ [T,Dh]` | 合计 `2BT²D` |
| O 投影 | `[BT,D] @ [D,D]` | `2BTD²` |
| SwiGLU 三个投影 | 两次 `[BT,D] @ [D,F]`，一次 `[BT,F] @ [F,D]` | `6BTDF` |

当序列长度 `T` 增长时，Q/K/V/O 与 FFN 投影随 `T` 线性增长；attention 分数和对 V 的加权都随 `T²` 增长。因此长上下文下，attention 的时间与注意力矩阵内存会最先成为主要成本。
