# 4090 D 的 Worker Prefill 性能分析

在 RTX 4090 D 上运行 Qwen3.8-27B 前四层结构、固定随机 BF16 权重、FlashInfer attention、Triton GDN 和原生 CUDA KV 写入。以已经包含三项调度优化的版本为共同基线。关闭 CUDA Graph，prefill 步预算为 1024 token，使用固定批次的 32 条 Weka 多轮请求。

## 时间分布

84 个测量 prefill 步的 CUDA event 跨度。每步中位数按该步内各层累加。区间包含该段内的 CUDA 提交空隙。GDN 核心和输入投影包含在 GDN 层里，attention 核心包含在全注意力层里。

| 阶段 | 每步中位数 | 累计 |
|---|---:|---:|
| 后端准备与模型前向 | 25.26 ms | 2191.9 ms |
| 四层 MLP | 15.01 ms | 1249.6 ms |
| 三层 GDN，含投影和门控 | 6.76 ms | 580.4 ms |
| GDN 输入投影 | 3.57 ms | 297.3 ms |
| GDN 核心 | 1.55 ms | 144.9 ms |
| 全注意力层，含投影 | 1.89 ms | 156.5 ms |
| FlashInfer attention 路径，含 KV 写入 | 0.39 ms | 31.2 ms |
| 输入准备 | 0.24 ms | 32.1 ms |

MLP 占后端准备与前向累计时间的 57%。分段探针会同步 GPU，这一轮用于定位热点。下面的服务 A/B 使用独立运行。 [分段原始数据](events.log) · [逐步汇总](profile-summary.json)

## 候选与服务 A/B

GDN 的两个输入 GEMM 合并后，1024 token 下从 1.181 ms 变为 1.196 ms，部分投影值发生变化。FP8 MLP 在同形状下从 3.879 ms 降到 2.641 ms，单层输出的相对 L2 误差约 6.5%。微基准用合成输入和权重。 [GEMM 数据](gemm.json)

服务实验只在 CUDA BF16 模型的 prefill MLP 使用按张量缩放的 FP8 GEMM。注意力与 decode 使用原配置。FP8 权重副本约占 1 GiB，首次量化在预热中完成。四轮按 BF16、FP8、FP8、BF16 顺序运行，每轮 32 条请求、512 个生成 token。

| 运行顺序配对 | TTFT p50 | TTFT p95 | 输出吞吐 |
|---|---:|---:|---:|
| BF16 先运行 | 452 → 386 ms | 686 → 591 ms | 151.4 → 169.3 tok/s |
| FP8 先运行 | 449 → 382 ms | 692 → 579 ms | 150.3 → 175.8 tok/s |

吞吐提高 11.8% 和 17.0%，TTFT p95 下降 13.8% 和 16.4%。两对对照均有 18/32 条请求改变生成文本。各版本自身的两轮输出一致。最早分歧出现在第 112 步，两版从开始到该步的完整 worker 计划可以逐步核对。独立抓取的 248,320 个 logits 相对 L2 误差为 13.5%，余弦相似度为 0.9908。原版前两名相差 0.0625，FP8 后两者名次反转。 [逐步服务 A/B](fp8-serving.json) · [Logits 汇总](logits-summary.json)

FP8 方案保存在实验副本生成脚本里。当前随机权重实验可以报告吞吐和数值变化。若考虑采用，需要真实权重上的任务质量评估。 [FP8 实验脚本](fp8_sources.py)

## 复现

在上一轮固定 Weka 实验的远端目录执行 `source env.sh`。以下命令复用 `fixed-after`、同一 checkpoint、tokenizer 和 Weka 输入。分析脚本与上一轮的 `fixed_ab.py` 放在目录根部。

```bash
python profile_sources.py fixed-after profile-after
python fixed_ab.py . --variant after --source-prefix profile --tag worker-profile
python gemm_probe.py output/gemm.json
cp -a fixed-after mlp-base
python fp8_sources.py fixed-after mlp-after
python fixed_ab.py . --source-prefix mlp --tag worker-mlp
python logits_sources.py .
python fixed_ab.py . --variant base --variant after --source-prefix logits --tag worker-logits
```

## 真实权重复测

后续在完整 Qwen3.5-2B 上做了配对质量与性能对照。ARC-Challenge 准确率下降 0.78 个百分点，长上下文检索两版均答对 64/64，但 FP8 的长输入吞吐在两对运行中下降 12.2% 和 7.9%。 [真实权重 A/B](../quality/REPORT.md)
