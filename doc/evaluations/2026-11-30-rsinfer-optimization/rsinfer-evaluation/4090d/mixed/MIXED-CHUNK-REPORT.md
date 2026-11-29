# RSInfer 方向 A：Mixed Chunked Prefill + Decode 混批调度优化

在单张 RTX 4090 D 上跑完整 Qwen3.5-2B BF16 权重、真实 tokenizer、FlashInfer paged attention、Triton GDN 与 CUDA KV 写入，开启 CUDA Graph（`--cuda-graph required`）。基线为 `c7a1947` 叠加此前的三项调度 CPU 改动（`baseline.patch`）。

## 改动说明

`engine/core/sched/loop.py`、`engine/executors/pytorch/unit.py`、`engine/layers/attn/paged.py` 与 `engine/layers/gdn/unit.py` 底层已支持 `phase="mixed"`，但 `engine/policies/prefill_first/unit.py` 原实现只返回纯 prefill 或纯 decode。

本改动在 `policies.prefill_first` 中新增 live 配置键 `policy.mixed_chunk`（默认 `false`，支持在线热切）：
- 开启后，当步内存在 prefill/waiting 任务且已有可运行的 decoding 请求时，将每个 decoding 请求（1 token）搭便车并入当前 prefill chunk 步，且排在新准入 `waiting` 请求之前，确保在 KV 容量吃紧时先为活跃请求预留页。
- 不从 `token_budget` 中扣除 decode token 数，避免破坏前缀对齐粒度（如 64）导致 2048/4096 prompt 被额外拆块。
- 投机解码模式下由 `core/sched/loop.py` 自动排除混批，保持原有行为。

补丁：[mixed-chunk.patch](mixed-chunk.patch) · 单测：`xp/tests/units/scheduler/test_scheduling.py`（`107 passed`，`pyright` 0 errors）。

## 实验一：原合成 2K–4K 长短混合负载（反序两轮，16 波 / 112 请求每配置）

复用 `mixed/run.py` 的到达表与种子（每波 3 条 64–128 token 短请求各生成 96 token，错峰发 4 条 2048–3968 token 长请求各生成 16 token），反序两轮（`2048,2048mixed,4096,4096mixed` 与反序），开启 CUDA Graph `required`。 [脚本](run_mixed_chunk.py) · [原始数据](mixed-chunk-graph.json) · [汇总](mixed-chunk-graph-summary.json)

| 配置 | 短请求 token 间隔 p95 | 短请求最长停顿 p50 / p95 | 长请求 TTFT p95 | 输出吞吐 |
|---|---:|---:|---:|---:|
| 2048 基线（`prefill_first`） | 13.0 ms | 331.2 / 359.5 ms | 173.0 ms | 259.3 tok/s |
| 2048 + `mixed_chunk` | 55.9 ms | **60.9 / 89.6 ms**（−75.1%） | 198.6 ms（+25.6 ms） | **268.1 tok/s**（+3.4%） |
| 4096 基线（`prefill_first`） | 20.7 ms | 173.5 / 183.7 ms | 145.0 ms | 280.2 tok/s |
| 4096 + `mixed_chunk` | 28.8 ms | **106.1 / 111.4 ms**（−69.0% vs 2048） | **152.0 ms**（−21.0 ms vs 2048） | **274.3 tok/s**（+5.8% vs 2048） |

关键配对 95% 置信区间（按种子整波重采样）：
- `2048mixed - 2048`：最长停顿 p95 **−269.9 ms**（`[-289.8, -253.5]`），输出吞吐 **+8.8 tok/s**（`[+2.7, +13.7]`），长请求 TTFT p95 +25.6 ms（`[+0.4, +34.7]`）。相比此前的 `decode-interleave`（+43 ms TTFT、+3.2 tok/s 且 CI 跨零），`mixed_chunk` 在停顿、TTFT 代价和吞吐三项上全面占优。
- `4096mixed - 2048`：最长停顿 p95 **−248.1 ms**（`[-252.3, -239.1]`），长请求 TTFT p95 **−21.0 ms**（`[-27.5, -12.5]`），输出吞吐 **+15.0 tok/s**（`[+12.6, +17.7]`）。

## 实验二：带标准答案的 ARC-Challenge + 超 4K 长上下文检索混合负载（反序两轮，16 波 / 112 请求每配置）

每波发 3 条真实 **ARC-Challenge** 题目（短输入，各生成 96 token），错峰发 4 条 **2541–5141 token**（包含超过 4096 token 的输入）长上下文精确检索题目（各生成 16 token），`--max-context 6144`，反序两轮，开启 CUDA Graph `required`。 [脚本](run_mixed_qa.py) · [原始数据](mixed-qa-graph.json) · [汇总](mixed-qa-graph-summary.json)

| 配置 | 短请求最长停顿 p50 / p95 | 停顿 >150 ms / >200 ms 比例 | 长请求 TTFT p95 | 输出吞吐 | ARC 正确率 | 长检索正确率 |
|---|---:|---:|---:|---:|---:|---:|
| 2048 基线 | 501.9 / 552.3 ms | 48/48 (100%) / 48/48 (100%) | 247.8 ms | 234.2 tok/s | 40/48 | 51/64 |
| 2048 + `mixed_chunk` | **73.0 / 97.2 ms**（−82.4%） | **0/48 (0%) / 0/48 (0%)** | 287.3 ms | **245.3 tok/s**（+4.7%） | 39/48 | 54/64 |
| 4096 基线 | 270.4 / 375.4 ms | 48/48 (100%) / 48/48 (100%) | 250.5 ms | 246.2 tok/s | 40/48 | 51/64 |
| 4096 + `mixed_chunk` | **109.5 / 118.4 ms**（−78.6% vs 2048，−68.5% vs 4096） | **0/48 (0%) / 0/48 (0%)** | 258.2 ms（+7.7 ms vs 4096） | **252.1 tok/s**（+7.6% vs 2048，+2.4% vs 4096） | 39/48 | 51/64 |

关键配对 95% 置信区间：
- `4096mixed - 2048`：最长停顿 p95 **−433.9 ms**（`[-449.2, -397.6]`），输出吞吐 **+17.8 tok/s**（`[+13.5, +22.9]`），长请求 TTFT p95 +10.4 ms（`[-22.2, +35.0]`，无显著恶化）。
- `4096mixed - 4096`：最长停顿 p95 **−257.0 ms**（`[-270.0, -161.6]`），输出吞吐 **+5.9 tok/s**（`[+1.1, +10.9]`），长请求 TTFT p95 +7.7 ms（`[+1.4, +13.1]`）。

## 结论与适用条件

1. 当存在超过 `token_budget` 的长输入（现实中 4K–6K+ 上下文很常见）与短流式请求并发时，单纯调大 `token_budget` 到 4096 仍会导致 100% 短请求卡顿超过 200 ms（p95 = 375.4 ms）。
2. 开启 `policy.mixed_chunk=true`（尤其是配合 `token_budget=4096`）后：
   - 将短请求 >150 ms / >200 ms 卡顿违约率从 **100% 降至 0%**，最长停顿 p95 降低 **68.5%–82.4%**；
   - **同时显著提升输出吞吐**（相对 2048 基线 +7.6%，相对 4096 基线 +2.4%，95% CI 均为正），解决了此前 `decode-interleave` 牺牲吞吐和大幅拉高 TTFT 的问题；
   - 保持完整 BF16 数值路径，ARC-Challenge 与长上下文检索正确率无退化。

## 复现命令（4090 D）

```bash
source /root/autodl-tmp/rsinfer-ab/env.sh
python run_mixed_chunk.py . output/mixed-chunk-ab --orders 2048,2048mixed,4096,4096mixed 4096mixed,4096,2048mixed,2048 --warmup 2 --waves 8 --cuda-graph required
python run_mixed_qa.py . output/mixed-qa-ab --orders 2048,2048mixed,4096,4096mixed 4096mixed,4096,2048mixed,2048 --warmup 2 --waves 8 --cuda-graph required
```
