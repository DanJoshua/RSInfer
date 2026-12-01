# RSInfer 控制面热更新实测

2026-11-30，单卡 RTX 4090 D，完整 Qwen3.5-2B BF16。空闲切换 `policy.mixed_chunk` 时，服务端 `check+plan` 中位耗时从 **2.733 s 降到 22.04 ms**，CLI 中位耗时从 **3.637 s 降到 0.886 s**。单文件源码 dry-run 的服务端耗时从 3.155 s 降到 0.190 s。[原始记录](control-apply-ab.json) · [汇总](control-apply-summary.json)

## 改动与正确性

- `core.manifest` 按文件清单和拓扑缓存最近 8 组诊断。另按模块、内容摘要、包类型、归属及框架标记缓存至多 2048 份文件分析结果。源码首次出现时提取配置读取、导入和规则检查所需信息。所有权、服务提供关系、导入目标等跨文件规则仍按候选树计算。每次调用返回独立诊断列表。
- `core.deps` 缓存 4 棵源码树。新旧文件清单相同时只固定一份快照，进程自省期间继续持有快照。清单变更单独判定，涉及 Python 变动时才构建所需的导入图。2048 项导入缓存保留原始目标名，在当前树上解析边。含单元清单的返回计划与缓存隔离。
- 共享库 `core.sourcetree` 为清单目录建立索引，沿模块的父目录找到最近的单元，保留嵌套单元和重复 ID 的原有处理顺序。
- 引擎改动共 5 个文件，均在两个控制面单元及其共享库 `core.sourcetree` 内。独立补丁另含两个测试文件。用原版的 49 个 manifest/deps 测试回放并记录函数返回值，22 组有序诊断和 37 份规划结果的序列化输出逐字节一致，覆盖完整动作、备注和诊断文本。独立比较 18 份快照的模块归属、顺序和两种拓扑下的有序诊断，54 条记录逐字节相同。[独立补丁](../control-apply-fast.patch)
- 基线服务实际执行补丁的源码 dry-run 和 apply。计划只在控制进程重载 `core.deps`、`core.manifest`，保留前端和调度器的空引擎检查。空闲时提交成功，随后配置热切的 `check+plan` 为 17.24 ms，HTTP 请求成功，前端、调度器、worker 的 PID 和 CUDA Graph 记录均保持一致。带流验收覆盖的是 live 配置切换。

本地 CPU 环境运行全项目 Pyright 得到 0 错误、0 警告，`tests/units/core` 为 59/59。因本地会话限制套接字绑定，进程间场景在单卡主机上用同一 Python 环境运行 `pytest tests/units/core tests/scenarios -n 4 -q`，基线 98/98、候选 105/105。上述比对的逐项输出和测试日志已归档。[验证记录](control-apply-verification.tar.gz)

## 同机反序 A/B

基线沿用 `after-dirb`，候选为其副本应用独立补丁。四次独立启动顺序为候选、基线、基线、候选。每次用同一部署 CLI、4096 token 预算、overlap、8 行、6144 上下文、2048 个 KV 页、96 个 GDN 槽，CUDA Graph 为 `required`，桶为 1、2、4、8。每版首轮 3 次往返、次轮 2 次往返。每次源码 dry-run 都只改 `policies/prefill_first/unit.py` 的一行注释，5 个改动的内容摘要各异，防止整树结果缓存直接命中。[实验脚本](bench_control_apply.py)

下表单位为秒，加速比取两组中位数之比。p95 使用最近秩法。各组样本数均小于 20，表中的 p95 同时是实测最大值。重复切换共享同一个服务进程，本次按描述统计报告。

| 场景与计时区间 | 每版次数 | 基线中位数 | 候选中位数 | 基线 p95 / 最大 | 候选 p95 / 最大 | 加速比 |
|---|---:|---:|---:|---:|---:|---:|
| 空闲配置 apply，check+plan | 10 | 2.7330 | 0.02204 | 3.6664 | 0.02559 | 124.00× |
| 空闲配置 apply，CLI | 10 | 3.6367 | 0.8858 | 5.0378 | 1.2024 | 4.11× |
| 带流配置 apply，check+plan | 4 | 2.6734 | 0.03624 | 3.1985 | 0.04124 | 73.77× |
| 带流配置 apply，CLI | 4 | 3.4638 | 0.8460 | 3.9945 | 0.8616 | 4.09× |
| 配置 check，CLI | 2 | 2.0841 | 0.2944 | 2.3095 | 0.2952 | 7.08× |
| 配置 dry-run，服务端事务 | 2 | 2.8317 | 0.02484 | 3.2506 | 0.02603 | 113.98× |
| 配置 dry-run，CLI | 2 | 3.1304 | 0.3497 | 3.5473 | 0.3521 | 8.95× |
| 单文件源码 dry-run，服务端事务 | 5 | 3.1547 | 0.1903 | 3.8322 | 1.1182 | 16.58× |
| 单文件源码 dry-run，CLI | 5 | 4.1428 | 1.2388 | 4.7615 | 2.0615 | 3.34× |

正式 apply 的阶段时间取自同一变更 ID 的 SQLite 原始 `timings_json`。dry-run 走提前返回路径，表中服务端事务取同一行 `finished_at − created_at`，含规划及其序列化等日志开销。CLI 用单调时钟覆盖整个子进程。历史 3.28–3.59 s 来自较早的 4 次切换，本次百分比和加速比均使用本轮反序实测基线。

- 空闲切换 CLI 中位数减少 2.751 s（75.6%）。10 次中的 7 次低于 1 s。候选两次独立启动后的首次切换分别为 1.186 s 和 1.202 s。候选的 commit 中位耗时为 0.382 s，基线为 0.506 s。
- 空闲配置切换的 `check+plan` 最大值 25.59 ms，低于方案的 30 ms 目标。带流切换中位数 36.24 ms，超过该目标，但其 CLI 最大耗时为 0.862 s。
- 每个启动块执行两次带流切换，每方向发 191 条短探针。每版合计 **764/764** 完成，两版共 **1528/1528** 完成。实际在 CLI 窗口内发起的探针分别为基线 531 条、候选 99 条。每次切换均有一条 1024-token 长流跨越两个引擎身份。两组均保持 PID 与 CUDA Graph 记录一致。[探针逻辑](test_mechanisms.py)
- 候选每块首次源码 dry-run 分别耗时 1.118 s 和 1.110 s（服务端），同块其余三个新注释依次为 0.187、0.190、0.185 s。首次编辑会填充规划器的导入缓存。全部样本均计入汇总。

## 单文件源码的剩余开销

第一版已实现两级诊断缓存和惰性依赖图。在首套完整 A/B 中，它将源码 dry-run 服务端中位数降到 1.270 s。随后在单卡主机上读取首个候选块的变更日志和 blob，在同一文件系统新建快照，离线计时真实的检查器和规划器。每次回放保留同一初始身份和配置，进程自省使用由已保存计划重建的本地应答。两个暖文件样本耗时 0.854、0.847 s，其中两次 `read_tree` 合计 0.758、0.754 s，导入提取各只有一次缓存失效。这个结果促成了最近父目录归属查找的改动。[第一版数据](control-apply-initial/control-apply-ab.json) · [第一版剖析](control-apply-initial/control-apply-source-profile.json) · [回放脚本](profile_control_source.py)

最终版以相同方式回放，两个暖样本的 `read_tree` 合计降到 0.035、0.040 s，整个检查与规划为 0.130、0.133 s。首次编辑需处理 252 个模块/版本的导入缓存缺失，共耗 0.680 s。离线结果用于归因，上表保留在线服务的实测耗时。[最终版剖析](control-apply-source-profile.json)

## 独立 CPU 静态检查

本地对两个实现输入同一份 319 文件、251 个 Python 模块、44 份单元清单的已物化快照和同一拓扑，交替切换配置。按上述反序启动四个独立解释器。每块首次检查单列，此后测 10 次。全部 44 次返回无诊断。仅测 `await Checker.check`，基线暖缓存中位数为 **698.467 ms**，候选为 **0.0149 ms**（每版 20 次）。基线首次检查为 1.156、1.068 s，候选为 0.923、0.792 s。[CPU 原始数据](control-apply-checker.json) · [复现实验](bench_control_checker.py)

公开的 CPU 检查记录将源码、实现和拓扑的本机绝对路径替换为角色标签或归档文件名，原始 JSON 的 SHA-256 为 `4283ebf05e7a5193b3f2df2bc05ea96c7f3b68ab4a7f638c3a1bcd5beb247a24`。拓扑文件的 SHA-256 与运行记录一致。验证压缩包保留十个成员的原始字节并清除归档属主等文件系统元数据。[检查器拓扑](control-apply-topology.json)

## 复现

仓库已有的 `prepare_capacity_sources.py` 可以从 `c7a1947` 及三份历史补丁重建实测 `after-dirb`。本轮已验证，从该基线应用控制面补丁得到的 319 个引擎文件与远端实验候选逐文件摘要一致。基线与候选的完整摘要在原始 JSON 的 `tree_sha256`，补丁 SHA-256 为 `c57ad0517a6e2c007c3789a54cadd1589f0ba914bfab971f5a2d762646a3fdce`。[基线准备脚本](prepare_capacity_sources.py)

独立 CPU 检查使用本 fork 提交 `23a7826efbe22fb5c09dbb6d5f749f6ae759d96b` 的引擎作为基线。应用本轮补丁后，把候选源码作为两臂共同分析的输入，可还原原始快照 `eb9033ac74350e48`。从仓库根目录用带有项目依赖的 Python 运行以下命令。

```bash
validation="$PWD/doc/evaluations/2026-11-30-rsinfer-optimization/rsinfer-evaluation/4090d/validation"
work=$(mktemp -d)
mkdir "$work/base"
git archive 23a7826efbe22fb5c09dbb6d5f749f6ae759d96b engine tests/units/core | tar -x -C "$work/base"
cp -a "$work/base" "$work/candidate"
git -C "$work/candidate" apply "$validation/../control-apply-fast.patch"
python "$validation/bench_control_checker.py" --baseline "$work/base" --candidate "$work/candidate" \
    --source "$work/candidate" --topology "$validation/control-apply-topology.json" --output "$work/checker.json"
```

已有单卡实验环境中，先将 `bench_control_apply.py` 和 `test_mechanisms.py` 放入同一目录，指定 `DRIVERS` 和补丁绝对路径 `PATCH`，使用新的候选和输出目录运行。

```bash
source /root/autodl-tmp/rsinfer-ab/env.sh
cp -a after-dirb after-control
git -C after-control apply "$PATCH"
flock -x validation/gpu.lock python "$DRIVERS/bench_control_apply.py" "$PWD" \
    "$PWD/output/control-apply-new" --baseline after-dirb --optimized after-control
```

从本仓库根目录可直接用原始数据复算，不需要 GPU 或模型。

```bash
v=doc/evaluations/2026-11-30-rsinfer-optimization/rsinfer-evaluation/4090d/validation
python "$v/bench_control_apply.py" . "$v" --summarize-only
```
