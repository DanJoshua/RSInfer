# RSInfer 优化实验客观记录汇总

本文档按时间与实验维度客观整理 `/home/woden/fumo` 工作区对开源项目 **RSInfer**（`xp/`，基线提交 `c7a1947ec1505d41db4ead4bdea0eaaf5e03757a`）开展的全部优化尝试、实测数据、统计置信区间、负面/中性结果及适用边界。所有数据均对应本地保留的原始 JSON 与汇总文件，可供复算核验。

---

## 1. 实验环境与代码基线

- **上游仓库与基线**：`xp/`（`c7a1947`），完整 BF16 推理模型为 `Qwen/Qwen3.5-2B`（24 层：18 层 GDN + 6 层 Full Attention，修订 `15852e8c16360a2fea060d615a32b45270f8a8fc`，权重 SHA-256 `aa33250c4fc64891ddfaba3a314fd9542ea371843c387178b425fbcc5ed680b1`）。
- **GPU 软件栈**：Python 3.12.3、PyTorch 2.11.0+cu130、Triton 3.6.0、FlashInfer 0.7.2、CUDA KV store、httpx 0.28.1。
- **实验硬件**：
  - 单卡 GPU：RTX 4090 D（24 GiB）；轻量本机对比：RTX 5070 Ti Laptop（12 GiB）。
  - 四卡 GPU：4× RTX 4090 D（每卡 24 GiB，128 核 Intel Xeon 8352V）。
- **代码补丁与版本对应**（296 个 `engine/` 文件经补丁重建后与实测目录逐字节一致）：
  - `B0`（`after/`）：`c7a1947` + [baseline.patch](rsinfer-evaluation/4090d/mixed/baseline.patch)（批量分配、prefill token 批量拷贝、单调度域直连），2048 预算、同步调度。
  - `B1`（`after-mixed/`，关闭混批）：4096 预算 + `sched.overlap=true`（四卡下同时开 `balance_prefill=true` 与 `overlap_lead_s=0.025`）。
  - 方向 A 补丁：[mixed-chunk.patch](rsinfer-evaluation/4090d/mixed/mixed-chunk.patch)（在 `policies.prefill_first` 增加 `policy.mixed_chunk` live 键，将活跃 decode 1-token 搭便车并入 prefill chunk，不扣减 `token_budget`）。
  - 方向 B 补丁：[decode-host-staging.patch](rsinfer-evaluation/4090d/mixed/decode-host-staging.patch)（`PagedAttnBackend` 与 `GDNAttnBackend` 预分配 8 槽 pinned staging ring buffer + `GraphPlan.run` 惰性清零）。
  - `C4`（`after-dirb/`）：`B1` + 方向 A + 方向 B。

---

## 2. 前期探索实验记录（CPU 调度 / 预热 / FP8 MLP / Decode 交替）

| 实验 | 模型与配置 | 实测结果 | 客观结论与局限 | 原始记录 |
|---|---|---|---|---|
| Weka 多轮 CPU 回放 | 32 会话、238 请求，CPU fixture | 批量分配等三项调度改动降低规划 CPU 时间 **23.6%–26.3%**；增量 LRU（`radix-index.patch`）在槽吃紧时将淘汰 CPU 从 12.11 降至 6.58 ms，容量充足时总规划略升。 | 纯 CPU 调度开销优化有效，且计划/输出完全一致。 | [REPORT.md](rsinfer-evaluation/REPORT.md) |
| 4090 D 调度改动端到端 A/B | 4 层 BF16 随机权重，固定 Weka 批次，CUDA Graph 关 | 四轮 144 步计划/输出逐条一致；两对吞吐变化 **−3.8% / +0.3%**，TTFT p95 变化 **+1.8% / −2.8%**。 | 基线调度规划仅占整组时间 **1.4%–2.3%**，单卡 GPU 端到端未见稳态提速。 | [4090d/REPORT.md](rsinfer-evaluation/4090d/REPORT.md) |
| 分长度预热 | 本机 5070 Ti 小模型 vs 4090 D 4 层模型 | 本机首条 512-token TTFT 从 338–591 ms 降至 ~33 ms；但 4090 D 首条 2048-token 仅省 ~6 ms，预热本身耗时 540–565 ms。 | 高度依赖环境，未作为通用优化合入。 | [prewarm/README.md](rsinfer-evaluation/local-gpu/prewarm/README.md) |
| FP8 Prefill MLP | 4 层随机权重 → 完整 Qwen3.5-2B | 随机模型吞吐 +11.8%/+17.0%；但**完整 Qwen3.5-2B 上长检索吞吐反降 −12.2%/−7.9%**，ARC-Challenge 准确率从 204/256 降至 202/256（−0.78 pp）。 | 2B 模型矩阵较小，动态量化开销盖过算力收益且精度不可证明等效，**弃用**。 | [worker-prefill/REPORT.md](rsinfer-evaluation/4090d/worker-prefill/REPORT.md) · [quality/REPORT.md](rsinfer-evaluation/4090d/quality/REPORT.md) |
| Decode 交替插入（`decode-interleave.patch`） | 完整 Qwen3.5-2B BF16，CUDA Graph 开，2048 预算 | 短请求最长停顿 p95 从 352 → 104 ms（−71%）；但短请求 TPOT p95 从 13.9 升至 **59.7 ms**，长请求 TTFT p95 增加 **+43 ms**，吞吐（282.1 tok/s）低于 `4096` 基线（299.3 tok/s，−5.7%）。 | 每次单独插纯 decode 步多读一整遍模型权重，代价高于直接混批。 | [mixed/REPORT.md](rsinfer-evaluation/4090d/mixed/REPORT.md) |

---

## 3. 单卡 RTX 4090 D 核心优化实验（方向 A + 方向 B + `sched.overlap`）

### 3.1 Worker 侧微基准（完整 Qwen3.5-2B BF16，CUDA Graph `required`）
- **方向 B Host Submit 分解**（`rows=4`，60 步 p50）：
  - `PagedAttnBackend.prepare`：**545.0 → 221.8 µs（−59.3%）**
  - `GDNAttnBackend.prepare`：**196.2 → 49.1 µs（−75.0%）**
  - `executor.submit` 总 host 耗时：**1487.4 → 678.8 µs（−54.4%）**
- **逐 token 一致性**：桶 `[1, 4, 8]` 下连续缩容/扩容（`5→4→3→2→1→5` 行）采样 token 逐位完全一致。
- **Overlap 效果**（`depth=1` vs `depth=2`）：`rows=1/4/8/16/32` 的单步 wall time 分别从 `5.18/5.85/6.06/6.46/7.21 ms` 降至 `4.46/5.12/5.31/5.73/6.40 ms`（+12.6% ~ +16.3%）。
- 详细记录：[DIR-B-REPORT.md](rsinfer-evaluation/4090d/mixed/DIR-B-REPORT.md)

### 3.2 分波混合到达 A/B（每配置 16 波 = 112 请求，反序两轮，CUDA Graph `required`）

**A. 合成 2K–4K 混合负载**（3 短 64–128→96 out + 4 长 2048–3968→16 out，[数据](rsinfer-evaluation/4090d/mixed/mixed-chunk-graph.json) · [汇总](rsinfer-evaluation/4090d/mixed/mixed-chunk-graph-summary.json)）：

| 配置 | 短请求 TPOT p95 | 短请求最长停顿 p50 / p95 | 长请求 TTFT p95 | 输出吞吐 |
|---|---:|---:|---:|---:|
| `2048` 基线 | 13.0 ms | 331.2 / 359.5 ms | 173.0 ms | 259.3 tok/s |
| `2048 + mixed_chunk` | 55.9 ms | 60.9 / 89.6 ms（−75.1%） | 198.6 ms（+25.6 ms） | 268.1 tok/s（+3.4%） |
| `4096` 基线 | 20.7 ms | 173.5 / 183.7 ms | 145.0 ms | 280.2 tok/s |
| `4096 + mixed_chunk` | 28.8 ms | 106.1 / 111.4 ms（−69.0% vs 2048） | 152.0 ms（−21.0 ms vs 2048） | 274.3 tok/s（+5.8% vs 2048） |

**B. 真实 ARC-Challenge + 超 4K 长检索混合负载**（2541–5141 token，方向 A + B + `overlap` 完整对照，[数据](rsinfer-evaluation/4090d/mixed/dirb-qa-graph.json) · [汇总](rsinfer-evaluation/4090d/mixed/dirb-qa-graph-summary.json)）：

| 配置 | 短请求 TPOT p50 | 短请求最长停顿 p50 / p95 | 停顿 >150 ms | 长请求 TTFT p95 | 输出吞吐 | ARC / 检索正确率 |
|---|---:|---:|---:|---:|---:|---:|
| `B0`（`2048` 默认） | 8.50 ms | 475.8 / 552.2 ms | 48/48 (100%) | 224.8 ms | 250.0 tok/s | 38/48 · 50/64 |
| `B1`（`4096 + ov`） | 4.99 ms | 181.9 / 205.7 ms | 48/48 (100%) | 214.4 ms | 369.7 tok/s | 40/48 · 49/64 |
| `C3`（`4096 + mixed + ov`） | 4.98 ms | 103.5 / 106.8 ms | 0/48 (0%) | 183.4 ms | 373.4 tok/s | 40/48 · 48/64 |
| `C4`（`C3 + Dir B`） | 5.00 ms | 103.3 / 106.8 ms | 0/48 (0%) | 185.1 ms | 378.7 tok/s | 40/48 · 48/64 |

- `C4 − B0` 95% CI：吞吐 **+128.8 tok/s** `[+120.9, +135.3]`（+51.5%），最长停顿 p95 **−445.3 ms** `[-456.6, -393.3]`（−80.7%），TTFT p95 **−39.8 ms** `[-91.6, -21.5]`。
- `C4 − B1` 95% CI：最长停顿 p95 **−98.9 ms** `[-111.4, -76.9]`，吞吐 **+9.0 tok/s** `[+3.8, +14.3]`。
- `C4 − C3`（方向 B 在 overlap 开启下的单独增量）：吞吐 +5.3 tok/s `[-1.7, +11.4]`（CI 跨零）；另测同步模式（`overlap=false`，[dirb-sync-summary.json](rsinfer-evaluation/4090d/validation/dirb-sync-summary.json)）为 261.82 → 264.48 tok/s（+1.02%，CI `[-1.14, +6.33]`）。

### 3.3 单卡持续泊松到达压测（90 s 轨迹，统计窗口 `[15s, 75s]`，反序两轮）
详细报告：[validation/REPORT.md](rsinfer-evaluation/4090d/validation/REPORT.md) · 数据：[poisson-medium.json](rsinfer-evaluation/4090d/validation/poisson-medium.json) · [poisson-high.json](rsinfer-evaluation/4090d/validation/poisson-high.json) · [poisson-stress12.json](rsinfer-evaluation/4090d/validation/poisson-stress12.json)

| 到达率（总请求数） | 配置 | 输出 tok/s | 短请求最长停顿 p95 | 停顿 >150 ms | 停顿 >200 ms | 长请求 TTFT p95 |
|---|---|---:|---:|---:|---:|---:|
| 2.0 req/s（1,116） | B0 / B1 / C4 | 136.9 / 137.1 / 137.1 | 193.6 / 107.4 / 99.2 ms | 42 / 0 / 0（/156） | — | 227.7 / 203.1 / 203.1 ms |
| 3.5 req/s（2,004） | B0 / B1 / C4 | 243.1 / 243.1 / 243.0 | 373.6 / 153.1 / 104.8 ms | 148 / 14 / 0（/276） | — | 220.8 / 246.6 / 224.1 ms |
| 12.0 req/s（4,300） | B1 / C4 | 776.9 / 780.1 | **701.0 → 159.0 ms** | **714 → 158（/882）** | **642 → 0（/882）** | 427.1 → 440.4 ms |

- **12 req/s 配对 95% CI（`C4 − B1`）**：最长停顿 p95 **−542.0 ms** `[-804.8, -390.0]`；>200 ms 违约率 **−72.8 pp** `[-81.0, -64.2]`；短请求 TPOT p95 **+17.3 ms** `[+1.0, +38.1]`（代价项）；TTFT p95 +13.3 ms `[-12.2, +30.9]`；吞吐 +3.2 tok/s `[-3.0, +10.1]`（三档均未打满饱和上限，交付量受固定到达率限制）。
- **严格可见答案质量（去思考段）**：12 req/s 下 ARC `479/882 → 478/882`，长检索 `398/530 → 410/530`（差值区间跨零，无退化证据，亦不足以做统计学等效证明）。

### 3.4 单卡并发扩展（128-in / 128-out，[scaling-summary.json](rsinfer-evaluation/4090d/validation/scaling-summary.json) · [scaling-32-slots160-summary.json](rsinfer-evaluation/4090d/validation/scaling-32-slots160-summary.json)）

| 提交并发（GDN 槽） | `B0` | `B0+DirB`（仅方向 B） | `C4`（完整版） | 备注 |
|---:|---:|---:|---:|---|
| 4（128 槽） | 426 tok/s | 410 tok/s | 682 tok/s | 方向 B 区间跨零 |
| 8（128 槽） | 779 tok/s | 791 tok/s | 1,256 tok/s | 方向 B 区间跨零 |
| 16（128 槽） | 1,409 tok/s | **1,452 tok/s**（+42.2，CI `[+19.5, +77.5]`） | 2,251 tok/s | 方向 B 统计显著 |
| 32（128 槽，实测峰值 25） | 1,400 tok/s | 1,444 tok/s | 2,361 tok/s | Radix 准入受 `slots // 5 = 25` 限制 |
| 32（160 槽，实测峰值 32） | 2,345 tok/s | 2,403 tok/s（+2.5%，CI `[-42.4, +153.9]`） | **3,707 tok/s**（+58.1%，CI `[+1,325, +1,394]`） | TPOT p50 11.38 → 6.37 ms；TTFT p95 +28.6 ms |

---

## 4. 四卡 DP（4×RTX 4090 D）多卡验证结果

完整报告：[validation/DP4-REPORT.md](rsinfer-evaluation/4090d/validation/DP4-REPORT.md)（`--gpus 0,1,2,3`，`sched.domains=4`，每卡 160 GDN 槽、4096 KV 页、CUDA Graph `required` 8 档桶）。

### 4.1 四卡并发扩展（32 / 64 / 128 并发，共 5,376 条请求，反序两轮，[dp4-scaling-summary.json](rsinfer-evaluation/4090d/validation/dp4-scaling-summary.json)）

| 总并发（每卡） | `B0` 端到端 / decode tok/s | `B0+DirB` 端到端 / decode tok/s | `C4` 端到端 / decode tok/s | `C4` vs `B0` 端到端 |
|---|---:|---:|---:|---:|
| 32（8/卡） | 2,630.9 / 3,100.4 | 2,453.7 / 2,898.9 | **4,340.7 / 5,932.0** | **+65.0%**（decode 1.91×） |
| 64（16/卡） | 4,067.2 / 5,003.0 | 4,106.7 / 5,044.3 | **7,056.3 / 10,941.6** | **+73.5%**（decode 2.19×） |
| 128（32/卡） | 6,024.5 / 7,642.9 | 5,950.8 / 7,819.6 | **10,818.6 / 19,122.8** | **+79.6%**（decode 2.50×） |

- 128 路颜色检索正确率：`B0` 1,015/1,024、`B0+DirB` 1,016/1,024、`C4` 1,020/1,024。
- 128 路 `C4` 下单进程客户端 `httpx` 出现批量读帧导致客户端测得 TPOT p50 偏低（0.04 ms），该档以端到端/稳态吞吐为准。

### 4.2 四卡持续泊松到达压力测试（24 req/s，共 8,364 条请求，零失败，反序两轮，[dp4-poisson-24-summary.json](rsinfer-evaluation/4090d/validation/dp4-poisson-24-summary.json)）
- 预试 36 req/s 时，`B1` 在第 78 秒因排队积压超过容器默认 `ulimit -n 1024` 出现 `ConnectError`（380/3121 失败）；改测 24 req/s（每卡 6 req/s，窗口 100% 在途）后四轮 8,364 条全部成功。
- 两版均为四卡强配置（`4096 + overlap + balance_prefill + overlap_lead_s=0.025`），仅差方向 A + B 代码：

| 指标（4×4090 D，24 req/s，统计窗口 2,794 条/配置） | `B1` 四卡强基线 | `C4` 四卡完整版 | 配对差值与 95% CI（`C4 − B1`） |
|---|---:|---:|---:|
| 短请求最长停顿 p50 / p95 / p99 | 359.6 / 598.1 / 899.0 ms | **166.4 / 197.1 / 209.2 ms** | p95 **−401.1 ms** `[-450.6, -321.8]`；p99 **−689.9 ms** `[-866.7, -416.1]` |
| 短请求断流 >200 ms 违约率 | 96.7%（1,586/1,640） | **3.4%（56/1,640）** | **−93.3 pp** `[-97.4, -88.6]` |
| 短请求 TPOT p95 / p99 | 166.4 / 330.8 ms | **145.0 / 165.6 ms** | p95 **−21.3 ms** `[-27.0, -17.1]`；p99 **−165.2 ms** `[-180.8, -149.4]` |
| 平均 / 峰值在途请求数 | 64.3 / 127 条 | **51.8 / 89 条** | 峰值积压 −29.9% |
| 长请求 TTFT p95 | 349.8 ms | 368.8 ms | +19.0 ms `[+4.1, +32.6]` |
| 可见答案正确率（ARC / 长检索） | 929/1,640 · 869/1,154 | 939/1,640 · 888/1,154 | ARC +0.61 pp · 检索 +1.65 pp |

---

## 5. 功能、机制与回归测试记录

| 检查项 | 结果 | 备注与局限 | 记录文件 |
|---|---|---|---|
| 官方 GPU 回归（4 个测试文件） | **41/41 通过** | 同进程连跑 41 项曾因后续随机权重 OOM 失败 10 项；释放进程后隔离复跑全部通过。 | [gpu-regression.log](rsinfer-evaluation/4090d/validation/gpu-regression.log) |
| CPU 调度、多域与契约测试 + `pyright` | **111/111 通过**，`pyright` 0 errors | 含新增 `sched.domains=2` 异构锁步（`mixed` + `decode`）与 `balance_prefill` 用例。 | [cpu-regression.log](rsinfer-evaluation/4090d/validation/cpu-regression.log) · [pyright.log](rsinfer-evaluation/4090d/validation/pyright.log) |
| Radix 前缀缓存 + `mixed_chunk` | 12/12 全对，复用 2,304–3,520 token，TTFT 中位数省 72.1 ms | 定向 worker 检查第 256 token 的 GDN conv/temporal 状态张量逐位一致。 | [mechanisms-summary.json](rsinfer-evaluation/4090d/validation/mechanisms-summary.json) · [mixed-worker-state.json](rsinfer-evaluation/4090d/validation/mixed-worker-state.json) |
| `policy.mixed_chunk` 双向在线热切 | 382 探针全部成功，PID/CUDA Graph 不变，停顿中位数 `184 → 107 → 182 ms` | 功能无中断；但 CLI 端到端耗时 **4.39–5.20 s**（检查/计划占 3.28–3.59 s），未达 1 秒目标。 | [mechanisms-raw.json](rsinfer-evaluation/4090d/validation/mechanisms-raw.json) |

---

## 6. 客观总结与适用边界

1. **确凿有效且收益显著的项**：
   - **方向 A（`policy.mixed_chunk`）**：在单卡与四卡高负载长短混合流下，将短请求最长停顿 p95/p99 降低 **67%–82%**，>200 ms 断流违约率从 **72.8%–100% 压降至 0%–3.4%**；在四卡 24 req/s 下连同 TPOT p95/p99 与峰值排队积压一起显著改善，代价仅为长请求 TTFT p95 小幅波动（约 +8 ~ +19 ms）。
   - **方向 B 配置（`sched.overlap`）+ 4096 预算 + 多卡 `balance_prefill`**：是端到端吞吐与 TPOT p50 的最大增益项（单卡分波 +51.5%、单卡 32 路 +58.1%、四卡 128 路 +79.6%）。
   - **方向 B 代码（pinned staging + 惰性清零）**：在 worker 侧稳定削减 **54.4%** 的 decode host submit 耗时（1487 → 679 µs）且逐 token 无损；端到端在单卡 16 并发下统计显著提升 +42.2 tok/s，在开启 `overlap` 或低并发下因大部分 host 耗时被 GPU 隐藏，端到端增量较小（约 +1% ~ +2.5%，部分档位 95% CI 跨零）。
2. **明确未达预期或弃用的项**：FP8 Prefill MLP（真实 2B 减速且精度下滑）、`decode-interleave`（吞吐/TTFT 代价过大）、单卡 CPU 调度优化（GPU 端到端占比过小）。
3. **尚未覆盖的边界**：
   - 多卡 DP+EP（如 4×SM100 上的 DeepSeek-V4.1 / DS1017，涉及 MoE All-to-All 通信与 EPLB）未在物理机实测，不从本文单卡/四卡 DP 结果直接外推；
   - 持续泊松到达流在 2 / 3.5 / 12（单卡）与 24 req/s（四卡）均未持续饱和，开环极限饱和吞吐上限尚未测出；
   - 当时纯 live 变更的 CLI 耗时为 4–5 秒。控制面优化和同机反序 A/B 见第 8 节。

---

## 7. 单卡后续：Decode 节奏修复与独立确认（2026-11-30）

仅四卡服务器关停，单卡 RTX 4090 D 保留用于后续工作。发现已有 `sched.prefill_interval` 在持续 prefill 积压时被零 decode 计数的特殊分支绕过；删除该分支，保留默认 interval=0，不改精度或接口。

探索与确认严格分开，interval=1 在独立 seed 20261130 的实验前选定。确认固定 4096 预算、overlap、32 行、90 秒泊松到达、[15,75] 秒窗口，两轮反序；三个阶段合计 **28,280 请求，零失败**。使用 2000 次配对时间块 bootstrap，报告逐指标描述性 95% 区间，不作整组显著性声明。

| 确认阶段 | 对照与候选 | 主要结果与代价 |
|---|---|---|
| 16 req/s，128 GDN 槽，8670 请求 | O1 同 interval=1 旧代码 → D1 修复 | 长 TTFT p95 7919.5→4636.7 ms（−41.5%）；窗口交付 899.4→953.8 tok/s（+6.0%），但 TPOT p50 增加2.19 ms，积压仍增长，不能称稳定最大容量。 |
| 12 req/s，128 槽，10940 请求 | B1/A/B/C4/D1 消融 | 仅 mixed 已消除 >200 ms 断流，但 TPOT p95 增加；仅 staging 无明确吞吐增益。D1 相对 C4 将最长停顿 p95 148.2→92.8 ms、TPOT p95 75.0→56.0 ms；吞吐基本由到达率决定。 |
| 16 req/s，160 槽，8670 请求 | O1 → D1，资源支持32路准入 | 长 TTFT p95 2791.8→1514.4 ms（−45.8%，差值区间[−1780.8,−1058.7] ms）；最长停顿 p95 154.1→105.1 ms。吞吐 +6.42 tok/s 区间[−39.98,+43.65]跨零，不能泛化128槽收益。 |

质量中性或改善并非所有档位成立：12 req/s 下 C4 可见检索 444/612，低于 A 的458/612（−2.29 pp，区间[−3.52,−0.68]），D1 为470/612；160槽 D1 为615/800，O1为625/800（−1.25 pp，区间[−5.76,+2.01]）。动态批次答案存在差异，不能宣称统计等效或模型能力改变。固定计划 A/A/B 检查32条记录一致，串行段和重叠排空后的 logits、已写入KV/GDN状态逐位一致，覆盖 mixed、图桶缩扩、前缀恢复和两步在途 decode；这没有定位全部动态答案差异。最初并发热改探针的差异及失败记录一并保留。

四个调度回归在旧代码均失败、候选均通过；调度/契约115/115，全量默认pytest **790/790**，438.20 s。GPU环境pyright有8项基线已有Triton类型错误，候选无新增诊断。受控热apply/回退24请求逐字一致，worker及graph不变。未改变默认配置；interval=1是当前负载下需做任务质量验收的候选，不直接外推到其他模型或物理多卡EP。

新增原始归档 `rsinfer-evaluation/4090d/validation/cadence-results-20261130.tar.xz` 含301证据文件（约62.9MB原文），压缩后15,913,532字节，SHA-256 `0c6b77277b519222be07d454df08168a420014d2843a58b793bf757da768537c`。已回传并逐文件校验，三个正式阶段在本地离线复算，与远端指标和区间在1e-9容差内一致；四份探索数据也可离线分析。源快照可由固定Git基线和保留补丁离线重建，三个engine哈希均匹配。

详细表格、区间、负面结果与使用范围见 [后续确认报告](CAPACITY-RESULTS.md)、[阶段评估](CAPACITY-REVIEW.md)，复算命令见 [说明](README.md)。fork内上述链接直接可用；工作区根目录阅读时对应 `xp/doc/evaluations/2026-11-30-rsinfer-optimization/`。

## 8. 单卡控制面静态检查、规划与热更新（2026-11-30）

完整 Qwen3.5-2B BF16，RTX 4090 D。在同一台机器上比较 `after-dirb` 与其应用控制面补丁的副本，运行顺序为候选、基线、基线、候选。每版共 10 次空闲配置切换、4 次带流切换和 5 次采用不同注释的单文件源码 dry-run。[原始数据](rsinfer-evaluation/4090d/validation/control-apply-ab.json) · [汇总](rsinfer-evaluation/4090d/validation/control-apply-summary.json)

| 中位耗时 | 基线 | 最终候选 |
|---|---:|---:|
| 空闲配置 apply，check+plan / CLI | 2.733 s / 3.637 s | 22.04 ms / 0.886 s |
| 带流配置 apply，check+plan / CLI | 2.673 s / 3.464 s | 36.24 ms / 0.846 s |
| 单文件源码 dry-run，服务端事务 / CLI | 3.155 s / 4.143 s | 0.190 s / 1.239 s |

空闲端到端中位耗时减少 75.6%，最大值仍有 1.202 s。候选的 764 条短探针全部完成，其中 99 条在 CLI 切换期间发起，4 条长流均跨越引擎身份变更。应用补丁本身也经在线验证，空闲时只重载两个控制面单元。源码 dry-run 使用事件日志的事务时间，每个新进程的首次源码编辑仍需约 1.11 s。首轮实测曾只有 2.44× 的源码事务加速，分析归属查找后再次修改并复测，最终为 16.58×。[完整报告与计时口径](rsinfer-evaluation/4090d/validation/CONTROL-APPLY-REPORT.md) · [独立补丁](rsinfer-evaluation/4090d/control-apply-fast.patch)

## 9. 单卡 Prefill / mixed 去同步（2026-11-30）

完整 Qwen3.5-2B BF16，RTX 4090 D，CUDA Graph required。以相同 C4 配置对照 `after-dirb` 和只叠加本轮补丁的源码。CPU 按步构造 GDN chunk 表，Paged attention 融合 KV 索引和 query 写入槽，执行器与两个后端复用 pinned 上传槽。[独立补丁](rsinfer-evaluation/4090d/prefill-mixed-sync-free.patch) · [实测报告](rsinfer-evaluation/4090d/validation/PREFILL-SYNC-REPORT.md)

| 测试 | C4 | C4 + SyncFree |
|---|---:|---:|
| 深度 2，S2 host submit 中位数 | 99.08 ms | 24.67 ms |
| 深度 2，S1 可取回结果中位数 | 124.29 ms | 98.45 ms |
| 分波，长 TTFT / 短请求最长停顿 p95 | 197.78 / 105.34 ms | 174.70 / 79.85 ms |
| 12 req/s，长 TTFT p95 / p99 | 412.44 / 492.03 ms | 378.29 / 462.67 ms |
| 12 req/s，短请求最长停顿 p95 / p99 | 134.80 / 138.84 ms | 112.62 / 118.65 ms |

分波反序 A/B 共 224 条计量请求，吞吐 383.73 → 392.38 tok/s。泊松反序 A/B 共 4300 条请求，全部完成；窗口交付 777.64 → 779.89 tok/s，差值区间 [−0.04,+5.08] 跨零。短请求超过 150 ms 的停顿 7/882 → 0/882，差值区间上界为零。可见 ARC 正确 476/882 → 478/882，可见检索正确 402/530 → 416/530。[分波原始数据](rsinfer-evaluation/4090d/validation/prefill-sync/qa.json) · [泊松原始数据](rsinfer-evaluation/4090d/validation/prefill-sync/poisson-stress12.json)

固定输入 13 条串行、2 条重叠记录的 logits 和采样 token 逐位一致；基线在首个 prefill 的 GPU `.tolist()` 触发同步异常，候选 16 次受检提交全部通过。暖态两个长 mixed 步的 pinned 分配调用 9/8 → 0/0，含新请求准入的其他步仍可能分配。完整两步的设备工作量相近，主线程可提前取回 S1 是主要收益。动态请求仍有文本和正确性差异。[微基准汇总](rsinfer-evaluation/4090d/validation/prefill-sync-micro-summary.json)

本地 Pyright 452 个文件零诊断。四个官方 GPU 测试文件合计 41/41 通过；独立空闲热更新重新捕获 1、2、4、8 行图桶，进程 PID 稳定，短与跨块长提示在更新前后均逐字一致。[GPU 回归](rsinfer-evaluation/4090d/validation/prefill-sync/gpu-regression.log) · [热更新](rsinfer-evaluation/4090d/validation/prefill-sync/hotapply.json)

## 10. GDN 因果卷积按有效块发射（2026-12-01）

单卡 RTX 4090 D，在 SyncFree 原始 Triton launcher 上使用 Qwen3.5-2B 的真实通道、输入步长与卷积宽度，采用合成 BF16 数据做直接内核实验。18 种布局的卷积输出、状态和哨兵全部通过逐位校验。[实验报告](rsinfer-evaluation/4090d/validation/GDN-CONV-BLOCK-TABLE-REPORT.md)

| 每步输入 | 单发配对差，µs/层 | 独立进程轮换 8 组缓冲配对差，µs/层 |
|---|---:|---:|
| 3968 + 3 个单 token | 0.00 | +0.26 |
| 2048 + 3 个单 token | −1.02 | +0.13 |
| 3968 + 31 个单 token | −100.35 | −73.60 |

差值为紧凑网格减原矩形网格。四行目标的内核速度未能重复改善，按预定门槛终止集成，生产路径采用 SyncFree。25 行的额外对照在轮换缓冲下节省 35.20 µs/层，客户端收益及该极端形状的实际频率尚未测量。[首轮](rsinfer-evaluation/4090d/validation/gdn-conv-blocks/kernel.json) · [复核及上传开销](rsinfer-evaluation/4090d/validation/gdn-conv-blocks/kernel-confirm.json)
