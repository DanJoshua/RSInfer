# RSInfer 优化成果加强验证实验方案

本文档定义面向导师交付的 **RSInfer（Qwen3.5-2B BF16）优化成果完整验证方案**，覆盖方向 A（`policy.mixed_chunk` 混批调度）与方向 B（CUDA Graph Decode Host Pinned Staging 优化 + `sched.overlap` 协同）。目标是以可复现、反序对照、带统计置信区间与任务正确率的证据，验证优化在持续稳态流量、高并发、核心机制兼容（热更新/前缀缓存/图重录）以及多调度域语义下的有效性与边界。

---

## 1. 实验环境与版本矩阵

### 1.1 硬件与软件基线
- **GPU 服务器**：单张 NVIDIA GeForce RTX 4090 D（24 GiB VRAM），实验目录 `/root/autodl-tmp/rsinfer-ab`（环境脚本 `env.sh`：Python 3.12、PyTorch 2.11.0+cu130、Triton 3.6.0、FlashInfer 0.7.2）。
- **模型权重**：完整 `Qwen/Qwen3.5-2B`（BF16，24 层，18 层 GDN + 6 层 Full Attention，修订 `15852e8c16360a2fea060d615a32b45270f8a8fc`）。
- **后端固定配置**：`--dtype bf16 --conv-dtype bf16 --cuda-graph required --page-size 16`，FlashInfer paged attention + Triton GDN + CUDA KV store，无量化降精度。
- **本地开发/CPU 测试**：`/home/woden/fumo/xp`，用于静态检查（`pyright`）与 CPU 单元/多域测试（`pytest`）。

### 1.2 受测版本与配置对照表

| 标识 | 源码目录 / 补丁 | `token_budget` | `policy.mixed_chunk` | `sched.overlap` | 用途 |
|---|---|---:|---|---|---|
| `B0`（默认基线） | `after`（`c7a1947` + `baseline.patch`） | 2048 | `false` | `false` | RSInfer 默认配置基线 |
| `B1`（强配置基线） | `after-mixed` | 4096 | `false` | `true` | 剥离预算与 overlap 后的强基线 |
| `C1`（方向 A 同步） | `after-mixed`（`mixed-chunk.patch`） | 4096 | `true` | `false` | 用于方向 B 同步消融对照 |
| `C2`（方向 A+B 同步） | `after-dirb`（`+ decode-host-staging.patch`） | 4096 | `true` | `false` | 量化方向 B 代码在同步模式下的净收益 |
| `C3`（方向 A + ov） | `after-mixed` | 4096 | `true` | `true` | 量化方向 A 在 overlap 下的净收益 |
| `C4`（完整优化版） | `after-dirb` | 4096 | `true` | `true` | 最终推荐配置（方向 A + B + overlap） |

---

## 2. 模块一：持续泊松到达（Continuous Poisson Arrival）稳态压测

### 2.1 验证目的
此前实验采用分波（wave）模式（每波全部完成后再发下一波）。本模块验证在**持续滚动到达、队列长期非空、KV 池反复分配与回收**的真实在线服务场景下，`C4` 相对 `B0` 和 `B1` 的吞吐、长尾停顿与 TTFT 优势是否依然稳定成立，且不产生队列雪崩。

### 2.2 负载设计
- **到达过程**：固定随机种子的泊松到达流（Poisson process），每轮持续提交 **90 秒**，前 15 秒作为预热窗口、最后排空尾部，取中间 **60 秒稳态窗口**（或按到达时间在 `[15s, 75s]` 内的所有完整请求）进行统计。
- **请求构成**（真实带标准答案任务混合）：
  - **60% 短流式请求**：来自 `quality/arc.json` 的真实 ARC-Challenge 题目（~80–160 输入 token），`max_tokens=96`，`ignore_eos=true`，`temperature=0`，`seed=123`。
  - **40% 长上下文检索请求**：合成精确键值检索题目，输入长度均匀分布于 **2500–5100 token**（包含 >4096 token 的输入），`max_tokens=16`，`ignore_eos=true`，`temperature=0`，`seed=123`。
- **两档到达率**（在同一到达表上反序运行）：
  - **中负载（Medium）**：`λ = 2.0 req/s`（稳态平均并发约 4–8，KV 充裕，贴近常规交互 SLA 场景）。
  - **高负载（High）**：`λ = 3.5 req/s`（稳态平均并发 8–16+，存在明显排队与频繁 chunk 交错，测试抗积压与尾部稳定性）。
- **服务资源配置**：`--max-rows 32 --max-context 6144 --set state.kv.pages=4096 --set state.gdn.slots=128 --mem-fraction 0.72 --cuda-graph required`。
- **对照与顺序**：对比 `B0`、`B1`、`C4`，反序两轮（Round 0: `B0, B1, C4`；Round 1: `C4, B1, B0`），确保温控与缓存热态漂移相互抵消。

### 2.3 核心指标与验收标准
- **指标**：
  1. 稳态输出吞吐（`output tok/s`）与请求完成率（`req/s`）；
  2. 短请求 TPOT（相邻 SSE token 间隔）p50 / p95 / p99；
  3. 短请求最长停顿（每条请求最大相邻 SSE token 间隔）p50 / p95 / p99；
  4. 短请求 SLA 违约率：最长停顿 **>150 ms** 与 **>200 ms** 的请求占比；
  5. 长请求 TTFT p50 / p95 / p99；
  6. 任务正确率（ARC-Challenge 与长上下文检索）。
- **验收标准**：
  - 全程 0 HTTP 错误、0 超时、0 worker 异常；
  - 中/高负载下 `C4` 相对 `B0` 吞吐显著提升且 95% 置信区间不跨零，短请求 >150 ms 违约率相对 `B0` 与 `B1` 大幅下降；
  - ARC-Challenge 与长检索正确率与 `B0` 无显著退化。

### 2.4 脚本与产物路径
- 压测脚本：`rsinfer-evaluation/4090d/validation/run_poisson.py`
- 原始数据与汇总：`rsinfer-evaluation/4090d/validation/poisson-{medium,high}.json`、`poisson-summary.json`

---

## 3. 模块二：RSInfer 官方 GPU 回归套件与专项机制验收

### 3.1 验证目的
证明方向 A 与方向 B 的改动没有破坏 RSInfer 的底层架构约束：CUDA Graph 捕获/回放/热重载显存零泄漏、Radix Prefix Cache 与 GDN 状态追踪逐 token 正确性、Overlap 一致性、以及控制面 live 配置热切。

### 3.2 测试项与执行命令

#### A. 官方 GPU 验收测试套件（在 4090 D 上针对 `after-dirb` 执行）
```bash
source /root/autodl-tmp/rsinfer-ab/env.sh
cd /root/autodl-tmp/rsinfer-ab/after-dirb
PYTHONPATH=engine:. pytest \
  tests/gpu/test_cuda_graph.py \
  tests/gpu/test_prefix_cache.py \
  tests/gpu/test_qwen38_overlap.py \
  tests/gpu/test_real_kernels.py -v
```
- **覆盖重点**：
  - `test_cuda_graph.py`：capture/replay、padding lane、依赖失效、多次重录后显存（allocated/reserved/free）不变；
  - `test_prefix_cache.py`：chunk 中间/末尾及 decode graph 回放保存/恢复 GDN 与 KV 状态；
  - `test_qwen38_overlap.py`：overlap 与同步逐 token 一致；
  - `test_real_kernels.py`：真 kernel（Triton/FlashInfer/CUDA）全路径对照。

#### B. 专项验收 1：`mixed_chunk=true` + `alloc.radix_cache=true` 多轮共享前缀一致性
- **设计**：构造 4 组多轮对话（每组共享 2048–3072 token 系统提示，后续轮次追加 128–512 token，与短流式请求交错并发），分别在 `radix_cache=true, mixed_chunk=false` 与 `radix_cache=true, mixed_chunk=true` 下运行。
- **核验**：
  1. 无状态追踪报错（`GDNAttnBackend._prefill_track` 与 `_decode_track` 均正确处理 mixed 中的 1-token decode 行）；
  2. 记录真实命中的缓存前缀 token 数与 TTFT 降幅，核对多轮回答正确率。

#### C. 专项验收 2：`policy.mixed_chunk` 在线热切（Live Config Apply）
- **设计**：用 `deploy/rsinfer.py serve` 启动完整 Qwen3.5-2B 服务（初始 `policy.mixed_chunk=false`），在持续发送请求流期间执行：
  ```bash
  python deploy/rsinfer.py control apply --run <run_dir> --config '{"policy.mixed_chunk": true}'
  python deploy/rsinfer.py control apply --run <run_dir> --config '{"policy.mixed_chunk": false}'
  ```
- **验收标准**：
  - 因为 `policy.mixed_chunk` 声明为 `binding = "live"`，两次 `apply` 均**不触发排空拒绝、不重启进程、不重录 CUDA Graph**，在 1 秒内提交；
  - 正在运行的在途请求无 503、无断流，且切换后新波次的最长停顿立即从 ~200+ ms 降至 ~100 ms 并可无损切回。

### 3.3 产物路径
- 测试脚本与日志：`rsinfer-evaluation/4090d/validation/test_mechanisms.py`、`gpu-regression.log`、`mechanisms-summary.json`

---

## 4. 模块三：高并发扩展曲线（`max_rows=32`）与方向 B 同步模式消融

### 4.1 验证目的
1. 验证 `max_rows=32`（覆盖 CUDA Graph 桶 `[1, 2, 4, 8, 12, 16, 24, 32]`）下，方向 B 的 pinned staging ring buffer 与 `GraphPlan` 惰性清零在更高并发（8 / 16 / 32 并发）时的正确性与吞吐扩展。
2. 此前端到端对照在 `overlap=true` 下测量，overlap 隐藏了大部分 host prepare 时间；本模块补充 **`overlap=false` 下的 `C1`（`after-mixed`）vs `C2`（`after-dirb`）** 反序端到端对照，直接呈现方向 B 代码省下的 host 时间在同步模式中的端到端收益。

### 4.2 实验设计
- **子实验 3A（纯 Decode 并发扩展曲线）**：
  - 并发档位：`C ∈ {4, 8, 16, 32}`，每条请求输入 128 token、生成 128 token，贪心解码。
  - 对比：`B0`（`overlap=false`，无 Dir B）、`B0+DirB`（`overlap=false`，含 Dir B）、`C4`（`overlap=true`，含 Dir B）。
  - 指标：总输出吞吐（`tok/s`）、单步 TPOT p50/p95、首 token 延迟 p50/p95。
- **子实验 3B（方向 B 同步模式混合负载消融）**：
  - 复用 `run_mixed_qa.py` 负载，反序两轮跑 `C1`（`4096mixed@after-mixed`）vs `C2`（`4096mixed@after-dirb`），均为 `overlap=false`、`--cuda-graph required`。
  - 指标：短请求 TPOT p50/p95、最长停顿 p95、长请求 TTFT p95、输出吞吐及配对 95% 置信区间。

### 4.3 产物路径
- 脚本与数据：`rsinfer-evaluation/4090d/validation/run_scaling.py`、`scaling.json`、`dirb-sync-ab.json`、`dirb-sync-summary.json`

---

## 5. 模块四：多调度域（`sched.domains > 1`）正确性验证与多卡适用边界

### 5.1 多卡情景是否需要实测的判断
- **架构分析**：
  - 对于 Qwen3.5/3.8 多卡数据并行（DP），每个 GPU worker 拥有独立的调度域（`sched.domains`）、模型权重副本、KV/GDN 状态池与 CUDA Graph 实例。方向 A（各域独立调用 `compose()`）与方向 B（各 worker 独立维护 staging buffer）在架构上均为 per-domain / per-worker 局部优化。
  - 多域场景唯一需要防回归的交互边界在于：`core/sched/loop.py` 要求所有域锁步推进（step together）——当域 0 跑 `mixed`（eager）而域 1 同时跑纯 `decode`（CUDA Graph），或开启 `sched.balance_prefill` / `sched.overlap` 时，不能出现状态错位、死锁或丢 token。
- **验证策略（遵循单卡范围约束）**：
  - **必做（CPU 单元测试）**：在 `xp/tests/units/scheduler/test_domains.py` 中新增多域（`sched.domains=2`）叠加 `policy.mixed_chunk=True` 与 `sched.overlap=True` 的测试用例，覆盖：
    1. 异构锁步：域 0 运行 `mixed` 步的同时域 1 运行纯 `decode` 步；
    2. 开启 `sched.balance_prefill=True` 时的跨域负载均衡与逐 token 精确匹配；
    3. 全部请求完成后账本一致性检查（`ledger.check() == []`）与零故障。
  - **报告边界声明**：在最终给导师的报告中明确界定——**端到端性能数据为单张 RTX 4090 D 实测，多调度域正确性已由单元测试验证，多卡 DP/EP 物理扩展性能留待多卡评测环境纳入后续验证**。不以单卡数据外推多卡扩展比。

---

## 6. 执行排期与风险控制

| 阶段 | 内容 | 预计耗时 | 依赖环境 |
|---|---|---:|---|
| 1 | 模块四：补写多域单元测试并跑全量 CPU 调度/契约测试 | ~3 分钟 | 本地 CPU |
| 2 | 模块二 A：在 4090 D 上跑官方 GPU 回归测试套件 | ~4 分钟 | 4090 D |
| 3 | 模块二 B+C：前缀缓存 + `mixed_chunk` 一致性与在线热切验证 | ~3 分钟 | 4090 D |
| 4 | 模块三：高并发扩展曲线（4/8/16/32）+ 方向 B 同步消融 | ~6 分钟 | 4090 D |
| 5 | 模块一：持续泊松到达（中/高负载，反序两轮）稳态压测 | ~10 分钟 | 4090 D |
| 6 | 数据回传、Bootstrap 95% CI 汇总、撰写导师总汇报文档 | ~3 分钟 | 本地 |

**实验控制纪律**：
- 每次服务启停均为全新冷启动进程（不复用反复 `apply` 后的进程做性能计时）；
- 所有 A/B 均采用反序两轮（AB / BA）抵消 GPU 温控与频率漂移；
- 每次测试结束确认 `nvidia-smi` 显存完全释放、无残留子进程；
- 保持 `xp/` 仓库干净（临时压测脚本与原始 JSON 全部放在 `rsinfer-evaluation/`，不污染 `xp/` 源码树）。

---

## 7. 最终交付物清单（面向导师）

1. **代码与独立补丁**：
   - `rsinfer-evaluation/4090d/mixed/mixed-chunk.patch`（方向 A）
   - `rsinfer-evaluation/4090d/mixed/decode-host-staging.patch`（方向 B）
   - `xp/tests/units/scheduler/test_scheduling.py`、`test_domains.py` 回归单测
2. **原始数据与统计汇总（JSON）**：
   - 分波合成 2K–4K：`mixed-chunk-graph.json` / `mixed-chunk-graph-summary.json`
   - 分波真实 ARC + 超 4K 检索：`dirb-qa-graph.json` / `dirb-qa-graph-summary.json`
   - 持续泊松到达：`validation/poisson-{medium,high}.json` / `poisson-summary.json`
   - 并发扩展与方向 B 同步消融：`validation/scaling.json`、`dirb-sync-ab.json`
   - 官方 GPU 回归与机制验收日志：`validation/gpu-regression.log`、`mechanisms-summary.json`
3. **总汇报文档**：
   - 汇总全部实验结论、95% 置信区间、任务正确率、适用条件边界与一键复现命令，并同步更新根目录 `HANDOFF.md`。
