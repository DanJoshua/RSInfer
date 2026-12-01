# RSInfer 热更新、预填充与 Decode 优化实验

更新至 2026-12-01。实验基于上游提交 `c7a1947ec1505d41db4ead4bdea0eaaf5e03757a`，测量 Qwen3.5-2B BF16 在单卡及四卡 RTX 4090 D 上的服务性能。[导师报告](ADVISOR-REPORT.md) · [完整实验记录](EXPERIMENT-RECORDS.md) · [上游仓库](https://github.com/open-agent-infra/RSInfer)

## 最近三轮单卡实验

| 方案 | 实测结果 | 复现材料 |
| --- | --- | --- |
| 控制面热更新 | 空闲配置切换时，服务端检查与规划中位数 2.733 s → 22.04 ms，完整 CLI 3.637 s → 0.886 s。已合入 fork。 | [计划](rsinfer-evaluation/4090d/CONTROL-APPLY-PLAN.md) · [结果与原始记录](rsinfer-evaluation/4090d/validation/CONTROL-APPLY-REPORT.md) |
| 预填充与混合步去同步 | 固定轨迹的 12 请求/秒泊松实验中，4,300 个请求全部完成。短请求最长停顿 p95 134.80 → 112.62 ms，长请求首 token 延迟 p95 412.44 → 378.29 ms。已合入 fork。 | [计划](rsinfer-evaluation/4090d/PREFILL-MIXED-SYNC-PLAN.md) · [结果与原始记录](rsinfer-evaluation/4090d/validation/PREFILL-SYNC-REPORT.md) |
| GDN 紧凑卷积网格 | 两个目标四行混合形状在独立复测中每层分别慢 0.26 和 0.13 µs，按预设门槛结束。fork 保留现有卷积网格。 | [计划](rsinfer-evaluation/4090d/GDN-CONV-BLOCK-TABLE-PLAN.md) · [初筛结果与原始记录](rsinfer-evaluation/4090d/validation/GDN-CONV-BLOCK-TABLE-REPORT.md) |

控制面与预填充优化各自在历史 `after-dirb` 基线上独立测量。当前 fork 同时包含这两项与此前的 decode 调度修复，组合版本的端到端收益仍待实测。此前持续负载的反序确认见[实验计划](CAPACITY-PLAN.md)、[确认结果](CAPACITY-RESULTS.md)和[阶段评估](CAPACITY-REVIEW.md)。

## 代码改动

- CPU 调度：批量分配、prefill token 批量拷贝、单调度域直连。
- Mixed Chunked Prefill：新增 live 配置 `policy.mixed_chunk`，将可运行 decode 请求并入 prefill chunk。
- Decode host staging：8 槽 pinned staging 缓冲区与 CUDA Graph 输入惰性清零。
- Decode 调度节奏：修复已有 `sched.prefill_interval` 在持续 prefill 积压时被绕过的问题，保留默认值 0。

保留上游及第三方许可证；修改文件有日期声明。FP8 MLP、增量 Radix LRU、decode 交替等实验原型只在证据目录保留，没有并入引擎。吞吐提升包含预算、overlap 等配置调整的贡献，不能全部归因于新增代码。

## 数据与复算

[rsinfer-evaluation/](rsinfer-evaluation/) 保存原始 JSON、补丁、脚本及历史报告。目录布局调整后，CPU 回放脚本改为通过 Git 定位仓库根目录；其余实验脚本保留实测版本。历史说明中的 `xp/` 表示本 fork checkout；GPU 脚本需要按 `--help` 配置模型、源码变体和输出目录。

从本 fork 根目录复算四卡泊松流结果，无需 GPU：

```sh
python3 doc/evaluations/2026-11-30-rsinfer-optimization/rsinfer-evaluation/4090d/validation/analyze_poisson.py \
  doc/evaluations/2026-11-30-rsinfer-optimization/rsinfer-evaluation/4090d/validation/dp4-poisson-24.json \
  --output /tmp/rsinfer-dp4-check.json
```

CPU 回放详见 [复现说明](rsinfer-evaluation/REPRODUCE.md)。将其中 `rsinfer-evaluation/` 路径替换为本目录下的同名子目录，并从本 fork 根目录运行。

后续 capacity 实验所用三个源码快照可在本地离线重建，无需原服务器：

```sh
python3 doc/evaluations/2026-11-30-rsinfer-optimization/rsinfer-evaluation/4090d/validation/prepare_capacity_sources.py \
  /tmp/rsinfer-capacity-sources
```

目标目录必须尚不存在。脚本从固定基线提交应用保留的 CPU、mixed、staging 和 cadence 补丁，生成 `after-mixed`、`after-dirb`、`after-cadence`，逐份校验实测 engine SHA-256，并写出补丁与源码 manifest。已在干净目录完整执行，三份快照均与实测版本一致。该步骤只重建代码；运行服务还需按实验记录准备模型、`quality/arc.json`、基准依赖和 CUDA 环境。

后续探索、正式确认、固定计划回放和包括失败探针在内的原始数据统一保存在 [cadence-results-20261130.tar.xz](rsinfer-evaluation/4090d/validation/cadence-results-20261130.tar.xz)（15,913,532 字节，SHA-256 `0c6b77277b519222be07d454df08168a420014d2843a58b793bf757da768537c`）。归档含 301 个证据文件、约 62.9 MB 原始内容，内置逐文件字节数与 SHA-256 manifest；回传后全部校验通过。源码快照、模型权重和缓存不重复打包。

在本 fork 根目录离线复算，例如：

```sh
V=doc/evaluations/2026-11-30-rsinfer-optimization/rsinfer-evaluation/4090d/validation
mkdir -p /tmp/rsinfer-cadence-evidence
tar -xJf "$V/cadence-results-20261130.tar.xz" -C /tmp/rsinfer-cadence-evidence
python3 "$V/analyze_capacity.py" \
  /tmp/rsinfer-cadence-evidence/validation/cadence-resources160-20261130/capacity-16.json \
  --run-root /tmp/rsinfer-cadence-evidence --output /tmp/rsinfer-resources160-check.json
```

复算需 NumPy，无需 GPU。三个正式阶段均已用本地 NumPy 2.5.1、2000 次重采样复算，与服务器 NumPy 2.5.4 的汇总及区间在 `1e-9` 绝对容差内一致；四份探索原始轨迹也成功离线分析。完整记录见 [离线核验](rsinfer-evaluation/4090d/validation/cadence-validation/offline-replay-verification.json)及[归档校验](rsinfer-evaluation/4090d/validation/cadence-validation/archive-verification.json)。服务器环境、全量测试、类型检查与固定计划摘要保存在同目录。

模型使用 `Qwen/Qwen3.5-2B`，修订 `15852e8c16360a2fea060d615a32b45270f8a8fc`；权重 SHA-256 为 `aa33250c4fc64891ddfaba3a314fd9542ea371843c387178b425fbcc5ed680b1`。模型权重、Python 环境和服务器运行目录不纳入 Git。

## 验证状态

2026-12-01 发布组合版本在 CPU 环境通过 Pyright（452 个文件，零诊断）。默认收集 799 项测试，其中可在本机会话独立执行的 473 项全部通过。其余用例涉及本地套接字等运行条件，本机尝试全量执行时遇到 ZeroMQ 绑定失败。三轮实验的六份汇总从 fork 内原始数据复算，与归档逐字节一致。预填充优化的 **41/41** 项 GPU 回归来自实验时的独立候选版本，本次发布未在 GPU 上重测组合版本。

后续修复已在依赖完整的单卡服务器完成全量默认测试 **790/790**、调度/契约 **115/115**、红绿回归、受控热更新和固定计划数值回放；静态检查有 **8 项旧代码也存在的 Triton 类型错误**，没有新增诊断。独立反序确认共 28,280 请求零失败。详细收益、质量波动与复现证据见 [后续结果](CAPACITY-RESULTS.md)和[评估](CAPACITY-REVIEW.md)。以下保留最初发布时的历史环境记录。

实验阶段记录：GPU 回归隔离复跑 41/41，CPU 调度及契约测试 111/111，pyright 0 errors；相关日志保留在证据目录。

2026-11-30 发布整理时重新尝试全量 pytest 与定向测试：当前会话沙箱在 ZeroMQ 绑定 IPC 套接字处导致进程 abort，全量运行已中止。pyright 在本会话无法解析环境中的依赖，返回 1112 errors（含 msgspec、torch、pytest missing imports），没有取得新的通过结果。发布整理没有修改优化算法，只加入修改声明、文档和回放路径调整。正式复现请在允许本地 IPC、依赖完整的环境运行：

```sh
uv sync --python 3.12 --extra cpu
uv run pyright
OMP_NUM_THREADS=1 uv run pytest -n 8
```

仅验证单卡与四卡 DP，不外推到 MoE 专家并行；持续泊松流尚未测出饱和吞吐上限。
