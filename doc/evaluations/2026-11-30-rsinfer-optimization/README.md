# RSInfer 调度与 Decode 优化实验

2026-11-30。基于 [open-agent-infra/RSInfer](https://github.com/open-agent-infra/RSInfer) 的 `c7a1947ec1505d41db4ead4bdea0eaaf5e03757a`，验证 Qwen3.5-2B BF16 在单卡及四卡 RTX 4090 D 上的服务性能。完整结果、负面实验与适用边界见 [实验记录](EXPERIMENT-RECORDS.md)，简报见 [导师报告](ADVISOR-REPORT.md)。

## 代码改动

- CPU 调度：批量分配、prefill token 批量拷贝、单调度域直连。
- Mixed Chunked Prefill：新增 live 配置 `policy.mixed_chunk`，将可运行 decode 请求并入 prefill chunk。
- Decode host staging：8 槽 pinned staging 缓冲区与 CUDA Graph 输入惰性清零。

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

模型使用 `Qwen/Qwen3.5-2B`，修订 `15852e8c16360a2fea060d615a32b45270f8a8fc`；权重 SHA-256 为 `aa33250c4fc64891ddfaba3a314fd9542ea371843c387178b425fbcc5ed680b1`。模型权重、Python 环境和服务器运行目录不纳入 Git。

## 验证状态

实验阶段记录：GPU 回归隔离复跑 41/41，CPU 调度及契约测试 111/111，pyright 0 errors；相关日志保留在证据目录。

2026-11-30 发布整理时重新尝试全量 pytest 与定向测试：当前会话沙箱在 ZeroMQ 绑定 IPC 套接字处导致进程 abort，全量运行已中止。pyright 在本会话无法解析环境中的依赖，返回 1112 errors（含 msgspec、torch、pytest missing imports），没有取得新的通过结果。发布整理没有修改优化算法，只加入修改声明、文档和回放路径调整。正式复现请在允许本地 IPC、依赖完整的环境运行：

```sh
uv sync --python 3.12 --extra cpu
uv run pyright
OMP_NUM_THREADS=1 uv run pytest -n 8
```

仅验证单卡与四卡 DP，不外推到 MoE 专家并行；持续泊松流尚未测出饱和吞吐上限。
