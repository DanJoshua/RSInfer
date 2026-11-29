# RSInfer 单卡加强验证 · 2026-11-30

## 配置与实验口径

在 RTX 4090 D 上运行完整 Qwen3.5-2B BF16，CUDA Graph required。驱动 595.91.07，Python 3.12.3，PyTorch 2.11.0+cu130，Triton 3.6.0，FlashInfer 0.7.2。B0 使用 2048 预算、同步调度，含前期 CPU 优化。B1 使用 4096 预算并开启 overlap。C4 在 B1 上增加混批调度和 decode host staging。B1 是衡量两项代码合计净贡献的对照。 [原计划](../VALIDATION-PLAN.md) · [历史分波结果](../PROGRESS-2026-11-29.md)

## 持续到达

每个配置各跑 90 秒，两轮顺序相反，同一档重用同一张到达表。吞吐统计第 15 至 75 秒实际收到的输出 token。延迟和质量按此窗口到达的请求计，待其全部结束。先取每条短请求最大的相邻流式 token 间隔，再跨请求取 p95。六个 10 秒块在各配置和正反两轮配对抽取，95% 区间仅描述这张到达表。相同题目在反序轮中重复出现。 [采集](run_poisson.py) · [复算](analyze_poisson.py)

| 到达率 | 配置 | 输出 tok/s | 短请求最长停顿 p95 | 短请求 >150 ms | 长请求首 token p95 |
|---|---|---:|---:|---:|---:|
| 2.0 请求/s | B0 | 136.92 | 193.6 ms | 42/156 | 227.7 ms |
| 2.0 请求/s | B1 | 137.11 | 107.4 ms | 0/156 | 203.1 ms |
| 2.0 请求/s | C4 | 137.09 | 99.2 ms | 0/156 | 203.1 ms |
| 3.5 请求/s | B0 | 243.11 | 373.6 ms | 148/276 | 220.8 ms |
| 3.5 请求/s | B1 | 243.05 | 153.1 ms | 14/276 | 246.6 ms |
| 3.5 请求/s | C4 | 243.03 | 104.8 ms | 0/276 | 224.1 ms |

中档共 1,116 条请求。C4 比 B0 的短请求最长停顿 p95 低 94.4 ms，配对 95% 区间为 [−122.4, −84.3] ms。相对 B1 再低 8.2 ms，区间 [−11.3, +24.1] ms。C4 比 B0 的输出速率差为 +0.18 tok/s，区间 [−5.65, +5.85]。强基线已满足中档样本内的 150 ms 目标。 [中档原始数据](poisson-medium.json)

高档共 2,004 条请求。C4 相对 B1 的停顿 p95 再降 48.3 ms，95% 区间 [−227.0, −7.0] ms。150 ms 违约率下降 5.07 个百分点，区间 [−10.32, −0.70]。吞吐差 −0.02 tok/s，区间 [−0.42, +0.50]。两档都未达到计划的吞吐显著提升标准。实测窗口平均在途数中档为 0.95–1.62，高档为 1.97–3.37。固定到达率限制了交付量，持续积压时的饱和容量仍待测量。全部 3,120 条请求完成，12 次服务健康检查成功，三类角色日志无 Python Traceback。 [高档原始数据](poisson-high.json) · [分轮、p99 和区间](poisson-summary.json)

**质量。** 原评分取输出中首个独立 A–D，可能取到思考段中的选项。本轮另按去除思考段后可见的首个选项计分，未给出选项计错。中档 B0/B1/C4 的 ARC 分别为 110/112/112（各 156 次），长检索为 69/75/81（各 94 次）。高档 ARC 为 195/196/194（各 276 次），长检索为 119/117/115（各 158 次）。高档 C4 相对 B0 的可见检索正确率差 −2.53 个百分点，95% 区间 [−10.61, +8.21]。高档 C4 有 43/158 条长检索在 16 个输出 token 内未给出可见选项。当前数据足以衡量指定预算下的使用体验，尚不足以证明质量等效。 [逐题输出及标准答案](poisson-high.json)

## 12 请求/秒压力补测

沿用相同的长短请求分布，B1、C4、C4、B1 各回放同一批 1,075 条请求，共 4,300 条，全部成功。60 秒统计窗口内每轮到达 441 条短请求和 265 条长请求。四轮平均在途 13.9–14.9 条，窗口内有请求在途的时间占 99.4%–99.6%，到达窗口结束后均在 0.7 秒内排空。该档能观察请求重叠时的停顿，饱和吞吐上限仍待测。 [逐请求数据](poisson-stress12.json)

| 指标 | B1 强基线 | C4 完整版 | 配对差值的 95% 区间（C4 − B1） |
|---|---:|---:|---:|
| 短请求最长停顿 p95 | 701.0 ms | 159.0 ms | [−804.8, −390.0] ms |
| 短请求最长停顿超过 150 ms | 714/882 | 158/882 | [−77.1, −48.3] 个百分点 |
| 短请求最长停顿超过 200 ms | 642/882 | 0/882 | [−81.0, −64.2] 个百分点 |
| 短请求相邻 token 间隔 p95 | 57.4 ms | 74.7 ms | [+1.0, +38.1] ms |
| 长请求首 token 延迟 p95 | 427.1 ms | 440.4 ms | [−12.2, +30.9] ms |
| 窗口输出 tok/s | 776.9 | 780.1 | [−3.0, +10.1] tok/s |

C4 显著缩短单条短请求遇到的最长断流，代价是相邻 token 间隔的 p95 增加了 17.3 ms。可见答案评分中，ARC 为 479/882 → 478/882，长检索为 398/530 → 410/530，差值区间均跨零。两轮重复同一批题，区间按同一到达表的六个时间块配对重采样。此档支持以减少短请求长停顿为目标采用 C4，吞吐收益和质量等效仍缺乏证据。 [逐轮指标与区间](poisson-stress12-summary.json)

## 并发与方向 B 消融

固定 4096 预算、混批开启、overlap 关闭，单独加入方向 B。每配置 112 条混合请求，吞吐 261.82 → 264.48 tok/s（+1.02%），差值 95% 区间 [−1.14, +6.33] tok/s。短请求最大停顿 p95 为 117.9 → 115.5 ms。ARC 两组均为 39/48，长检索为 50/64 → 51/64。 [同负载原始数据](dirb-sync-ab.json) · [区间和逐轮对照](dirb-sync-summary.json)

每条请求 128-token 输入、128-token 生成。在原计划的 128 槽下，每配置四档合计 480 条正式请求。下表为端到端输出 tok/s，含排队、prefill 和末尾排空。方向 B 单独在 16 并发提高 42.2 tok/s，95% 区间 [+19.5, +77.5]。在 4 和 8 并发时区间跨零。Radix 的并发准入上限按 GDN 槽数除以 5 取整，即使设置了 32 行，128 个槽也最多同时准入 25 个请求。客户端时间戳证实三种配置在原定 32 路的每波均只有 25 条流重叠。 [准入公式](../../../xp/engine/core/state/alloc/radix.py) · [原始时间戳](scaling.json) · [配对区间](scaling-summary.json)

| 提交并发（GDN 槽） | B0 | 仅加方向 B | C4 |
|---:|---:|---:|---:|
| 4 | 426 | 410 | 682 |
| 8 | 779 | 791 | 1,256 |
| 16 | 1,409 | 1,452 | 2,251 |
| 32（128 槽，峰值 25） | 1,400 | 1,444 | 2,361 |
| 32（160 槽，峰值 32） | 2,345 | 2,403 | 3,707 |

**实际 32 路。** 补到 160 槽后，三种配置各测正反两轮，每轮四波。24 波均出现 32 条流同时处于首、末 token 之间，共 768 条正式请求。方向 B 单独相对 B0 增加 58.7 tok/s（+2.5%，95% 区间 [−42.4, +153.9]）。C4 相对 B0 增加 1,362.1 tok/s（+58.1%，区间 [+1,325.1, +1,394.4]），包含预算及 overlap 的贡献。三组首 token 延迟 p95 分别为 266.1、274.5、294.7 ms。C4 的 token 间隔中位数从 B0 的 11.38 降至 6.37 ms，首 token p95 多等了 28.6 ms。槽数补测与原曲线分时执行，版本差值在各自槽数下做配对。区间以四个不同波次为单位重采样，同一波的正反两轮始终成对保留。 [32 路原始记录](scaling-32-slots160.json) · [32 路逐轮汇总](scaling-32-slots160-summary.json)

32 路的简易颜色检索在 B0、方向 B、C4 各答对 256、254、254 次。128 道题各跑两遍。C4 两轮均未在 128 个输出 token 内给出评分器可识别的颜色，均为同一道 `trial-32-3-28`（black）。相同提示在 128 槽的 C4 两轮也失分。该题可用于后续定位批次组成与输出变化的关系。 [配对输出](scaling-32-slots160.json)

## GPU 官方回归

逐项核对四个官方文件，41 个不同用例全部通过。第一次同进程运行有 31 项通过、10 项在创建后续随机权重时发生 CUDA OOM。释放 pytest 进程后，单独执行 overlap 套件，真实 kernel 套件复用首轮官方生成的四层 fixture，退出码均为零。官方套件采用各自的测试模型；完整 2B 的服务实测见持续到达及专项机制。 [41 项清单](gpu-regression.log) · [首次日志](gpu-first-run.log) · [overlap 复跑](gpu-overlap-isolated.log) · [kernel 复跑](gpu-kernels-isolated.log)

## 前缀缓存与热切

四组各三轮的共享前缀对话在三种设置下各答对 12/12。开启 Radix 后，混批开关两侧的八条后续请求均实际复用 2,304–3,520 个 token。保持混批开启，对比禁用缓存，配对首 token 延迟节省中位数为 72.1 ms。混批开关两侧有一条对话的全文不同。自然到达没有命中 mixed 步中恰好保存 decode 行状态的边界，定向 worker 用例将 1-token decode 与 97-token prefill 混批，在第 256 个 token 检查 GDN。保存的 conv 和 temporal 张量与对应行逐位一致，两次采样也与纯 decode 一致。 [原始数据](mechanisms-raw.json) · [worker 状态](mixed-worker-state.json)

双向在线 apply 都提交，两条在途请求分别跨过对应的配置切换。382 条探针均完成，进程 PID 与图录制记录一致。三波按关、开、关顺序分别出现 0、6、0 个混批步，短流最长停顿中位数为 184、107、182 ms。带流量的两次命令耗时 5.20 和 4.39 秒，其中检查与计划分别占 3.59 和 3.28 秒。空闲时也要 4.41 和 5.00 秒。在线切换功能通过，1 秒 CLI 端到端目标未达到。 [机制验收明细](mechanisms-summary.json) · [命令分段与原始探针](mechanisms-raw.json)

## 多调度域

两域同时启用 overlap 和混批，断言同一 epoch 分别执行 mixed 和纯 decode。当两域剩余行数相同、待算 prompt token 分别是 12 和 2 时，开启负载均衡将第三个请求从域 0 改派到域 1。逐请求输出与参考 token 一致，两域账本最终一致。CPU 调度及契约套件 111 项通过。多卡物理通信与吞吐待实测。 [新增用例](../../../xp/tests/units/scheduler/test_domains.py) · [测试日志](cpu-regression.log) · [静态检查](pyright.log)

## 复现

远端实验根目录为 `/root/autodl-tmp/rsinfer-ab`。保留 `env.sh`、`base/`、三个源码快照、`qwen35-2b/` 和 `quality/arc.json`。将本轮脚本放在 `validation/`，将 `run_mixed_qa.py` 放在根目录。沿用模型修订 `15852e8c16360a2fea060d615a32b45270f8a8fc`、httpx 0.28.1。从该目录执行 `bash validation/reproduce.sh`，每次在 `output/` 下新建结果目录并串行使用 GPU。 [一键复现](reproduce.sh) · [环境变量](../remote-env.sh) · [题集](../quality/arc.json) · [混合负载脚本](../mixed/run_mixed_qa.py)

重建服务源码时，`base/` 为 Git 提交 `c7a1947ec1505d41db4ead4bdea0eaaf5e03757a`，复制后依次应用以下补丁。`base + baseline.patch` 对应 `after/`，在此基础上加 `mixed-chunk.patch` 对应 `after-mixed/`，再加 `decode-host-staging.patch` 对应 `after-dirb/`。本地重建后一共 296 个 engine 下的 Python/TOML 文件与当前实测源码版本逐字节相同。 [CPU 基线](../mixed/baseline.patch) · [方向 A](../mixed/mixed-chunk.patch) · [方向 B](../mixed/decode-host-staging.patch)

本地从 `xp/` 运行 `uv run --extra cpu pytest tests/units/scheduler tests/units/contracts -q`。仅复算已有服务数据时，在本目录用含 NumPy 的 Python 运行以下命令。

```bash
python summarize_scaling.py ablation dirb-sync-ab.json /tmp/rsinfer-sync-summary.json
python summarize_scaling.py scaling scaling.json /tmp/rsinfer-scaling-summary.json
python summarize_scaling.py scaling scaling-32-slots160.json /tmp/rsinfer-32-summary.json
python analyze_poisson.py poisson-medium.json poisson-high.json --output /tmp/rsinfer-poisson-summary.json
python analyze_poisson.py poisson-stress12.json --output /tmp/rsinfer-stress12-summary.json
```
