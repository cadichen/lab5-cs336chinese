# M1 报告：Byte-level BPE 分词器

- 姓名/学号：陈楷迪 525033910015
- 代码 commit：`5e3a2d6`（M1 完成提交）
- 环境：Python 3.13.18；Linux 6.18.58 WSL2；CPU 运行。

## 验收与小语料实验

执行以下命令：

```sh
uv run python -m tokenizer_lab_code.cli pretokenize \
  --input tokenizer_lab_data/tiny.txt --output var/m1/counts.json
uv run python -m tokenizer_lab_code.cli train \
  --cache var/m1/counts.json --variant naive --vocab-size 280 \
  --trace --output var/m1/tokenizer.json
uv run python -m lab_tools.check m1
```

`tiny.txt` 预分词得到 31 个不同 pre-token、58 次 pre-token 出现。目标词表大小为 280，实际词表大小也是 280，共进行了 23 次 merge。预分词用时 0.00327 s；从缓存读取并训练的 BPE 用时 0.00439 s（均为本次极小语料的一次测量，仅作功能记录）。验收结果为 **49 passed**。

前 8 次合并如下；pair 以 UTF-8 bytes 的十六进制表示：

| 步数 | pair | 频次 | 合并后的可读含义（适用时） |
| ---: | --- | ---: | --- |
| 1 | `68 65` | 10 | `h` + `e` → `he` |
| 2 | `74 6865` | 7 | `t` + `he` → `the` |
| 3 | `61 6e` | 7 | `a` + `n` → `an` |
| 4 | `61 74` | 6 | `a` + `t` → `at` |
| 5 | `61 61` | 6 | `a` + `a` → `aa` |
| 6 | `20 746865` | 5 | 空格 + `the` |
| 7 | `ef bc` | 3 | UTF-8 多字节字符的一部分 |
| 8 | `6c 6f` | 3 | `l` + `o` → `lo` |

## 算法要点

对 pre-token `aaa`，相邻位置中有两个 `aa`：位置 `(0, 1)` 和 `(1, 2)`，所以统计 pair 频次时贡献 2（再乘该 pre-token 在语料中的出现次数）。但一轮合并从左向右且不重叠，合并 `(a, a)` 后得到 `(aa, a)`，只进行一次合并。这避免了同一 byte 同时属于两个 merge。

当候选 pair 频次相同，实现选择 bytes 二元组字典序较大的 pair；比较的是 `(left_bytes, right_bytes)`，不是两者拼接后的 bytes。训练阶段的这个确定性规则保证同一数据每次训练结果相同。

编码阶段不重新统计待编码文本的频次。它按照训练过程记录的 merge rank（越早训练出的 merge，rank 越小）依次应用规则，因此编码行为由训练好的 tokenizer 决定，而不是由当前输入文本临时决定。

## 编码/解码记录

对文本 `你好，hello world!🙂<|endoftext|>`，训练出的模型输出：

```text
ids = [278, 273, 266, 270, 111, 279, 100, 33, 240, 159, 153, 130, 256]
decoded = "你好，hello world!🙂<|endoftext|>"
```

这覆盖了中文、全角标点、英文、emoji，以及训练时配置的特殊 token `<|endoftext|>`。特殊 token 被作为边界处理，普通 BPE merge 不会跨越它。

roundtrip 成功只说明当前 `encode` 与 `decode` 在该输入上彼此可逆；它不能独立证明编码正确。例如，错误地按当前频次而非 merge rank 合并、错误的 tie-break，或漏掉本应发生的 merge，都可能仍生成一组可以被同一解码器还原的 token IDs。因此还需要用已知的 merge rank、特殊 token 边界和参考测试核对；本项目的 M1 验收已覆盖这些行为。

## 选做 B：增量 BPE

已实现增量版，并运行：

```sh
uv run python -m tokenizer_lab_code.cli compare \
  --cache var/m1/counts.json --vocab-size 280 --debug \
  --output var/m1/compare.json
uv run pytest tokenizer_lab_tests/test_incremental.py -q
```

比较结果 `equal: true`，实际词表大小 280；增量版测试为 **9 passed**。

另在固定样本 `tests/fixtures/tinystories_sample.txt` 上关闭 debug，使用 2 个预分词进程、500 词表进行 3 次交替顺序的 A/B 重复计时。该样本预分词得到 274 个不同 pre-token、884 次出现；输入准备时间不计入 BPE 训练时间。机器为 13th Gen Intel Core i5-13500H（16 个逻辑 CPU）。

| 轮次 | 运行顺序 | naive (s) | incremental (s) | naive / incremental |
| ---: | --- | ---: | ---: | ---: |
| 1 | naive → incremental | 0.5107 | 0.0351 | 14.56× |
| 2 | incremental → naive | 0.3046 | 0.0326 | 9.36× |
| 3 | naive → incremental | 0.4300 | 0.0351 | 12.25× |
| 平均 | — | 0.4151 | 0.0342 | 12.12× |

每版另运行一次 `/usr/bin/time -v`：naive 峰值常驻内存为 29,084 KiB，incremental 为 29,452 KiB。两个进程均以退出码 0 完成。增量版的索引维护带来少量额外内存，但避免每轮对全部 pre-token 重扫，因此在这个固定样本中显著更快。该结果只适用于此样本和配置，不能直接外推到完整 TinyStories 或 OWT。

## 尚未完成的选做实验

以下内容不属于 M1 必做验收，当前也没有相应产物，因此未报告为已完成：

- TinyStories 10K / OpenWebText 32K 的全量 tokenizer 训练、数据来源与缓存校验和；
- 最长普通 token、两种大语料词表差异，以及验证文档压缩率/跨语料表现分析。

本次小语料产物位于 `var/m1/`：`counts.json`、`tokenizer.json` 和 `compare.json`。提交或归档时应一并保留这些文件；`var/` 默认被 Git 忽略。
