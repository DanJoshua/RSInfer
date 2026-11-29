# RSInfer 方向 B：CUDA Graph Decode Host 准备开销优化与 `sched.overlap` 协同评测

在单张 RTX 4090 D 上跑完整 Qwen3.5-2B BF16 权重、真实 tokenizer、FlashInfer paged attention、Triton GDN 与 CUDA KV 写入，开启 CUDA Graph（`--cuda-graph required`）。

## 问题定位（4090 D 实测剖析）

对完整 Qwen3.5-2B 的 CUDA Graph decode 步做分段剖析（`rows=4`，60 步中位数）：
- 未开 `sched.overlap` 时，端到端短请求单步 decode p50 高达 **8.50 ms**（而 4090 D 上纯 worker `depth=2` 单步仅 **5.12 ms**），约 **3.4 ms/步** 消耗在 CPU/IPC 同步气泡与 host 准备上。
- 单独剖析 worker `executor.submit` 的 host 耗时（**1487.4 µs**）：
  - `PagedAttnBackend.prepare`：**545.0 µs**（每步 3 次 `on_device()` 重复 `pin_memory()` + 临时 GPU tensor 分配 + D2D `.copy_()`）。
  - `GDNAttnBackend.prepare`：**196.2 µs**（每步 `pin_memory()` + 临时 GPU tensor + `fill_` + `mapping[rows]` gather + `copy_`）。
  - `GraphPlan.run`：每步当 `n < bucket` 时无条件执行 `inputs[n:].zero_()`、`positions[n:].zero_()`。

## 代码改动（无损，纯 Host/Staging 路径）

补丁：[decode-host-staging.patch](decode-host-staging.patch)

1. `xp/engine/layers/attn/paged.py`（`PagedAttnBackend`）：为 CUDA Graph decode 预分配 8 槽 pinned staging ring buffer（`_stage_i64`、`_stage_indptr`），通过 `array` + `torch.frombuffer` 填充后直接异步 `copy_(..., non_blocking=True)` 写入图固定 buffer，消除每步 3 次 `pin_memory()`、临时 GPU 分配与 D2D 拷贝。
2. `xp/engine/layers/gdn/unit.py`（`GDNAttnBackend`）：为 CUDA Graph decode 预分配 8 槽 pinned staging ring buffer（`_stage_slots`），直接从 `batch.ids("gdn.slots")` 构造整桶槽位（含 `PAD_SLOT`）并单次异步 H2D 写入 `mamba_cache_indices`，消除每步 `pin_memory()`、`fill_`、`mapping[rows]` 与 D2D 拷贝。
3. `xp/engine/core/plan/graph.py`（`GraphPlan.run`）：记录上次有效行数 `_last_n`，仅在 `n < _last_n` 时清零 `n:_last_n`，稳态 decode 下消除每步 2 次 `zero_()` kernel 启动。

### 正确性与微基准验证（4090 D）

- **逐 token 一致性**：在完整 Qwen3.5-2B BF16、桶 `[1, 4, 8]`、连续缩容与扩容序列（`5 → 4 → 3 → 2 → 1 → 5` 行）下，改动前后采样 token **逐位完全一致**。
- **单元测试**：`tests/units/executors/test_cuda_graph.py`、`test_paged_attention.py`、`tests/units/scheduler/test_scheduling.py` 共 **63 passed**。
- **Worker Host Submit 降幅（`rows=4`，60 步 p50）**：
  - `attn.prepare`：**545.0 → 221.8 µs（−59.3%）**
  - `gdn.prepare`：**196.2 → 49.1 µs（−75.0%）**
  - `executor.submit` 总 host 耗时：**1487.4 → 678.8 µs（−54.4%）**

## 端到端反序 A/B：真实 ARC-Challenge + 超 4K 长上下文检索混合负载

与方向 A 相同的带标准答案混合负载（每波 3 条 ARC-Challenge 短题生成 96 token，错峰 4 条 2541–5141 token 长检索题生成 16 token），`--max-context 6144`，`--cuda-graph required`，反序两轮（共 16 波 / 112 请求每配置）。
[原始数据](dirb-qa-graph.json) · [汇总与 95% 区间](dirb-qa-graph-summary.json)

| 配置（CUDA Graph `required`） | 短请求 TPOT p50 | 短请求最长停顿 p50 / p95 | 卡顿 >150 ms 比例 | 长请求 TTFT p95 | 输出吞吐 | ARC / 检索正确率 |
|---|---:|---:|---:|---:|---:|---:|
| RSInfer 默认基线（`2048`） | 8.50 ms | 475.8 / 552.2 ms | 48/48 (100%) | 224.8 ms | 250.0 tok/s | 38/48 · 50/64 |
| `4096 + overlap` | **4.99 ms** | 181.9 / 205.7 ms | 48/48 (100%) | 214.4 ms | 369.7 tok/s（+47.9%） | 40/48 · 49/64 |
| `4096 + mixed_chunk + overlap`（方向 A + overlap） | **4.98 ms** | **103.5 / 106.8 ms** | **0/48 (0%)** | **183.4 ms** | 373.4 tok/s（+49.4%） | 40/48 · 48/64 |
| **`4096 + mixed_chunk + overlap + Dir B`**（方向 A + B） | **5.00 ms** | **103.3 / 106.8 ms** | **0/48 (0%)** | **185.1 ms** | **378.7 tok/s（+51.5%）** | 40/48 · 48/64 |

关键配对 95% 置信区间（按种子整波重采样）：
- **完整方案（方向 A + B + `overlap`）vs 默认基线（`2048`）**：
  - 输出吞吐：**+128.8 tok/s（+51.5%，95% CI `[+120.9, +135.3]`）**
  - 短请求 TPOT p50：**8.50 → 5.00 ms（−41.2%）**
  - 短请求最长停顿 p95：**−445.3 ms（−80.7%，95% CI `[-456.6, -393.3]`）**，>150 ms 违约率 **100% → 0%**
  - 长请求 TTFT p95：**−39.8 ms（−17.7%，95% CI `[-91.6, -21.5]`）**
- **完整方案 vs `4096 + overlap`（剥离 budget 与 overlap 后的方向 A + B 代码净收益）**：
  - 短请求最长停顿 p95：**−98.9 ms（−48.1%，95% CI `[-111.4, -76.9]`）**，>150 ms 违约率 **100% → 0%**
  - 长请求 TTFT p95：**−29.4 ms**
  - 输出吞吐：**+9.0 tok/s（+2.4%，95% CI `[+3.8, +14.3]`）**
- **方向 B 代码单独叠加在 `4096mixed+ov` 上**：
  - Worker decode host submit 降幅 **−54.4%**；端到端吞吐再增 **+5.3 tok/s**（`373.4 → 378.7 tok/s`，95% CI `[-1.7, +11.4]`，因 `overlap` 已隐藏大部分 host 耗时，但在同步模式或更高并发/更小步耗时下 host 节省可直接兑现）。

## 复现命令（4090 D）

```bash
source /root/autodl-tmp/rsinfer-ab/env.sh
python run_mixed_qa.py . output/dirb-qa-ab \
  --orders 2048@after-mixed,4096+ov@after-mixed,4096mixed+ov@after-mixed,4096mixed+ov@after-dirb \
           4096mixed+ov@after-dirb,4096mixed+ov@after-mixed,4096+ov@after-mixed,2048@after-mixed \
  --warmup 2 --waves 8 --cuda-graph required
```
