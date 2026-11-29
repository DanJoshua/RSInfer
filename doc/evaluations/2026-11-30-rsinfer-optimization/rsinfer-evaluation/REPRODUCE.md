# 复现 RSInfer 多轮 CPU A/B

从包含 `xp/` 的工作区目录运行。原始测量用 Linux、CPython 3.13.12，并将回放进程固定在逻辑 CPU 8。可将 `RSINFER_CPU` 换成另一颗逻辑 CPU，也可以省略。

```sh
uv venv --python 3.13 /tmp/rsinfer-replay-venv
uv pip install --python /tmp/rsinfer-replay-venv/bin/python \
  'msgspec==0.22.0' 'pyzmq==27.3.0'

curl --fail --location \
  https://huggingface.co/datasets/semianalysisai/cc-traces-weka-062126-256k/resolve/8fecd2fc56694469f758f0afbbb6335ad3043740/traces.jsonl \
  --output /tmp/rsinfer-weka-traces.jsonl
printf '%s  %s\n' e39cd2ff3eba21d4a3664be51da743ac3d2149a1933898cafc7bfeac8147eeef \
  /tmp/rsinfer-weka-traces.jsonl | sha256sum --check

RSINFER_PYTHON=/tmp/rsinfer-replay-venv/bin/python RSINFER_CPU=8 \
  bash rsinfer-evaluation/run.sh /tmp/rsinfer-weka-traces.jsonl /tmp/rsinfer-replay-results 3
python3 rsinfer-evaluation/summarize.py /tmp/rsinfer-replay-results \
  > /tmp/rsinfer-replay-results/summary.json
```

`run.sh` 从基线 Git 提交导出代码，在临时目录分别应用索引补丁和批量分配补丁。每种容量与代码组合跑三轮，第二轮反转版本顺序。KV 页大小为 4 token，三个容量组合的 KV 页 / GDN 槽数为 6500 / 64、250000 / 64 和 250000 / 4096。

每轮 JSON 保存会话 ID、准入记录、淘汰记录、输出摘要及逐次 CPU 计时。淘汰触发数以请求 ID 去重，指标包括请求在准入、reserve 或 commit 中触发的调用。Profile 在 KV 页吃紧的同一负载上单独运行，对比增量 LRU 与增量 LRU 加批量分配。

```sh
python3 -m pstats /tmp/rsinfer-replay-results/before.prof
python3 -m pstats /tmp/rsinfer-replay-results/after.prof
```

在 pstats 中输入 `sort cumulative`、`stats radix.py` 或 `stats pool.py` 查看对应调用。已保存的 [原始记录](results/) 包含 36 次计时回放和两次 profile。

## Prefill token 拼接 A/B

两边都应用批量分配补丁。实验组额外应用 [调度器补丁](prefill/scheduler.patch)，使用同一批 238 个请求，在 KV 页吃紧和容量充足两种工况各跑三轮。对每种工况，两个版本生成的输出摘要与 worker 计划中行号、位置、token 数和 token 内容的摘要均相同。

```sh
RSINFER_PYTHON=/tmp/rsinfer-replay-venv/bin/python RSINFER_CPU=8 \
  bash rsinfer-evaluation/prefill/run.sh /tmp/rsinfer-weka-traces.jsonl /tmp/rsinfer-prefill-results 3
```

[已保存的汇总](prefill/summary.json) 取各轮 CPU 总耗时的中位数。原始 JSON 和日志在 [prefill 目录](prefill/)。

## 单调度域路由 A/B

两边都应用批量分配和 prefill token 拼接补丁，实验组再应用 [单调度域路由补丁](routing/scheduler.patch)。回放输出摘要与计划列摘要在每种容量下都一致。[汇总数据](routing/summary.json)

```sh
RSINFER_PYTHON=/tmp/rsinfer-replay-venv/bin/python RSINFER_CPU=8 \
  bash rsinfer-evaluation/prefill/run.sh /tmp/rsinfer-weka-traces.jsonl /tmp/rsinfer-routing-results 3 routing
```

## 三项调度优化消融

```sh
RSINFER_PYTHON=/tmp/rsinfer-replay-venv/bin/python RSINFER_CPU=8 \
  bash rsinfer-evaluation/applicability/run.sh /tmp/rsinfer-weka-traces.jsonl /tmp/rsinfer-ablation
python3 rsinfer-evaluation/applicability/summarize.py /tmp/rsinfer-ablation
```

脚本以同一个 Git 版本为基线，分别应用批量分配、prefill token 批量拷贝和单调度域路由补丁，再测三项合用。每组运行三轮，汇总前按容量检查完整计划记录和输出哈希。已保存的 [消融结果](applicability/summary.json) 包含每轮计时。
