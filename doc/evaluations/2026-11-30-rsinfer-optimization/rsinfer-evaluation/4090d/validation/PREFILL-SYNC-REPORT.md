# Prefill / mixed 步去同步的单卡实测

2026-11-30，NVIDIA GeForce RTX 4090 D，完整 Qwen3.5-2B BF16。连续提交两个 mixed 步时，第二步占用 worker 主线程的时间中位数从 **99.08 ms 降到 24.67 ms**，第一步采样结果可提前 **25.84 ms** 取回。在分波混合请求中，客户端观测的短请求最长停顿 p95 从 **105.34 ms 降到 79.85 ms**，长请求首 token 延迟（TTFT）p95 从 **197.78 ms 降到 174.70 ms**。[方案](../PREFILL-MIXED-SYNC-PLAN.md) · [独立补丁](../prefill-mixed-sync-free.patch)

## 实现与对照

以历史实验源码 `after-dirb` 运行 C4，对同一源码应用本补丁后运行 SyncFree。两臂的 token 预算均为 4096，启用 mixed chunk 和调度重叠，CUDA Graph 设为 `required`。worker 采用 Triton GDN 和 FlashInfer paged attention。两臂使用同一份权重、数据与实验主机。历史控制面补丁和后续调度补丁均独立于此次 A/B。[源码与驱动校验值](prefill-sync/sources.json)

- **GDN** 在 CPU 上用请求行、真实 GDN 槽和本步长度生成前缀和、初始状态标志及 chunk 索引。按步上传打包的索引和初始状态标志，18 层重复使用。前缀跟踪用同一组行偏移和 chunk 偏移定位要保留的中间状态或末尾状态。Triton 包装器支持预计算表，仍接受旧调用签名。
- **短批次** 保留输出核原有块长 `BT=min(64,max(16,next_power_of_2(T)))`。当整个 batch 的 token 总数满足 `0<T<64` 时，每个非空行的长度都不超过 `T≤BT`，按 BT 或 64 分块都恰有一块，两张表都是该行的 `(行号,0)`。实现复用相同索引，并保留向输出核显式传不同表的接口。长度 64、65 及真实多块长行均做了固定输入校验。
- **Paged attention** 合并上传行号、长度及两个指针表。Triton 在生成 KV 索引的同一 kernel 内写出 query 后缀的 int64 物理槽，消去逐行 GPU 切片与拼接。reference 实现和旧版自定义 KV 索引实现均有兼容路径。
- **执行器** 从 CPU 已知的长度、起点、采样行生成 token/位置与末位索引等输入。共用的上传辅助类为每个实例维护 8 个 pinned 槽，按需扩容，以 CUDA event 查询保护仍在 DMA 的源槽；超过环容量时可临时分配。每次 CUDA 上传生成独立的 device tensor。改动集中在 worker 侧的 9 个引擎文件，另有 3 个回归测试文件。

## 固定计划、逐位结果与同步断言

每臂独立启动完整模型。逐条核对输入包摘要、logits 的 dtype、形状与全部 BF16 字节摘要，以及实际采样 token。**13 条串行记录、2 条重叠记录全部一致**。覆盖单行 7 token、行长分别为 `[5,1,1]`、`[30,1,1]`、`[62,1,1]`、`[63,1,1]` 的 mixed，以及同一长请求的 17、3968、2048 token 连续分块和后续 decode。两长步各与三行 decode 混批，第一长步只采样三行，第二长步采样全部四行。[基线记录](prefill-sync-micro-baseline.json) · [候选记录](prefill-sync-micro-candidate.json)

内核预热后，只在完整的 `executor.submit()` 调用区间设置 `torch.cuda.set_sync_debug_mode("error")`。基线在首个 7-token prefill 的 `fla/index.py` 对 GPU 张量调用 `.tolist()` 时触发预期异常。候选的 **16 次受检提交全部通过**，含两步连续在途。该断言覆盖此路径上 PyTorch 同步检查器可见的操作。另一次暖态回放单独记录 Python 层 `pin_memory()` 和 pinned 分配调用。两长步分别从 **9、8 次降到 0、0 次**。含新请求准入的样本仍在 `worker.batch` 与 `state.gdn_slots` 有 3–4 次调用，环的初次分配或扩容也需要 pinned 内存。[校验与计时脚本](bench_prefill_sync.py)

## 两步在途的 worker 时间

两臂各重复 12 对。S1 为 3968 prefill + 3 decode，S2 为 2048 prefill + 3 decode。主线程依次 submit S1、submit S2、取回 S1 和 S2 的结果。可回传时间从开始提交 S1 计至 S1 的 `finish()` 返回。下表单位为 ms。[微基准汇总](prefill-sync-micro-summary.json)

| 指标 | C4 中位数 | SyncFree 中位数 | C4 p95 | SyncFree p95 |
|---|---:|---:|---:|---:|
| S1 host submit | 25.34 | 24.46 | 27.33 | 34.43 |
| S2 host submit | 99.08 | 24.67 | 101.82 | 34.55 |
| S1 结果可回传 | 124.29 | 98.45 | 127.19 | 98.69 |
| S1 device | 98.80 | 98.37 | 99.11 | 98.58 |
| S2 device | 54.45 | 53.64 | 56.12 | 53.67 |
| 两步全部完成 | 153.44 | 152.09 | 155.27 | 152.27 |

S2 占用主线程的中位时间减少 74.41 ms（75.1%）。刚提交完 S2 时，基线 12/12 次的 S1 已 ready，候选 12/12 次仍在执行，主线程已经可以回到事件循环。两步全部完成的中位时间只缩短 1.35 ms，空闲 S1 的 host p95 在这 12 个样本中有所上升。这里的 p95 取最近秩，12 个样本时即为最大观测值。

## 负载 A · ARC 与长检索分波到达

每波 3 条 ARC-Challenge 和 4 条约 2.5K–5.1K token 的检索请求，配置为 8 行、64 GDN 槽。按 C4、SyncFree、SyncFree、C4 依次独立启动；每次 2 波预热、8 波计量，每臂共 112 条计量请求。短请求最长停顿先取每条 ARC 流中相邻 SSE token 的最大间隔，再对请求取分位数。吞吐取各完整计量波的输出。按相同波的种子配对，两轮共同保留，重采样 2000 次。区间为候选减基线的逐指标描述性 95% bootstrap 区间。[原始请求](prefill-sync/qa.json) · [分波分析](prefill-sync/qa-summary.json)

| 指标 | C4 | SyncFree | 差值 [95% 区间] |
|---|---:|---:|---:|
| 长请求 TTFT p50，ms | 137.54 | 135.40 | −2.15 [−3.15, −2.04] |
| 长请求 TTFT p95，ms | 197.78 | 174.70 | −23.08 [−28.26, −8.63] |
| 短请求最长停顿 p95，ms | 105.34 | 79.85 | −25.49 [−26.89, −24.19] |
| 短请求全部 token 间隔 p95，ms | 35.10 | 32.15 | −2.95 [−4.74, +0.87] |
| 输出吞吐，tok/s | 383.73 | 392.38 | +8.66 [+7.04, +10.15] |

短答正确数 38/48 → 39/48，长答 47/64 → 48/64。两轮各有 7/56、8/56 对请求的完整文本摘要不同；同一版本跨轮的对应差异也有 9/56、8/56。固定 worker 输入的逐位验证与动态服务下的可见答案分别报告。

## 负载 B · 12 req/s 持续泊松到达

同一条 90 s 到达序列按 C4、SyncFree、SyncFree、C4 回放；每次 656 短、419 长，共 **4300/4300 条请求完成**。所有服务最终健康检查均为 HTTP 200。配置为 32 行、128 GDN 槽，graph 桶为 1、2、4、8、12、16、24、32。按计划到达时间选取 [15,75) s 的请求，追踪到每个响应结束；输出吞吐则只累计该窗口实际交付的 token。每轮窗口内 441 短、265 长，其中 86 条长请求超过 4096 token。六个 10 s 到达时间块配对重采样 2000 次，同一时间块的两轮及两臂整体保留。区间描述此次固定到达流上的波动。[原始逐请求与 SSE 记录](prefill-sync/poisson-stress12.json) · [指标、区间与运行诊断](prefill-sync/poisson-summary.json)

| 指标 | C4 | SyncFree | 差值 [95% 区间] |
|---|---:|---:|---:|
| 长请求 TTFT p95，ms | 412.44 | 378.29 | −34.15 [−56.03, −27.95] |
| 长请求 TTFT p99，ms | 492.03 | 462.67 | −29.36 [−52.82, −14.11] |
| 短请求最长停顿 p95，ms | 134.80 | 112.62 | −22.18 [−28.44, −19.02] |
| 短请求最长停顿 p99，ms | 138.84 | 118.65 | −20.19 [−27.32, −16.30] |
| 短请求最长停顿 >150 ms | 7/882（0.79%） | 0/882（0%） | −0.79 个百分点 [−2.40, 0.00] |
| 窗口交付，tok/s | 777.64 | 779.89 | +2.25 [−0.04, +5.08] |
| ARC 可见答案正确 | 476/882（53.97%） | 478/882（54.20%） | +0.23 个百分点 [0.00, +0.45] |
| 检索可见答案正确 | 402/530（75.85%） | 416/530（78.49%） | +2.64 个百分点 [−0.49, +6.08] |

两个独立启动轮次的最长停顿 p95 均下降，分别为 136.99 → 107.34 ms 和 133.69 → 112.77 ms。7 次超过 150 ms 的停顿都出现在第二轮 C4，两臂均无超过 200 ms 的窗口短请求。窗口实际到达的输出需求约 776.27 tok/s，交付吞吐差值区间跨零，此实验支持尾延迟改善，尚无充分证据支持持续吞吐提升。

可见答案计分剔除 `<think>` 内容，以可见文本开头的有效选项作答，未给出选项也计入分母。驱动原有的宽松解析另录得 ARC 523/882 → 522/882、检索 439/530 → 452/530；同一检索题在两版本之间既有答对变答错（21），也有答错变答对（34）。仅测试了单卡、单个模型和一个固定到达种子，当前样本不足以判定动态服务质量等效或提升。

## 回归与复现

本地 Pyright 1.1.414 检查项目配置覆盖的 452 个文件，0 错误、0 警告。CPU 执行器和 reference kernel 单测 82/82，通过的独立边界检查还覆盖 2080 种短 GDN 表、1024 种 paged 布局、非零前缀跟踪及旧六参数 KV kernel 的执行。[静态检查](prefill-sync/pyright.log) · [CPU 单测](prefill-sync/cpu-unit.log) · [边界脚本](prefill-sync/check_cpu_edges.py) · [边界测试日志](prefill-sync/cpu-edges.log)

4090 D 上执行四个官方测试文件，合计 **41/41 通过**。其中 `test_cuda_graph.py` 9 项、`test_qwen38_overlap.py` 1 项、`test_prefix_cache.py` 3 项、`test_real_kernels.py` 28 项。测试使用仓库的 GPU fixture，后两个文件复用 overlap 测试生成的四层 BF16 权重。上文的逐位比较和所有性能 A/B 用完整 2B 权重。[GPU 回归日志](prefill-sync/gpu-regression.log)

本地沙箱的 ZeroMQ bind 中止了包含 scheduler IPC 的组合单测。在单卡主机上用同一候选源码重跑完整组合（全部 executor 单测、worker prefix cache 和 speculation），82/82 通过。[主机组合回归](prefill-sync/worker-regression.log)

在空闲的 C4 服务上实际应用 SyncFree 实验候选。dry-run 规划重载 6 个 worker 单元，正式变更提交成功，frontend、scheduler、worker PID 均保持一致。1、2、4、8 行图桶重新捕获一次，保留显存仍为 65,011,712 字节。关闭 radix 缓存后，5-token 短提示及 4615-token 跨块长提示在更新前后各生成 16 个 token，文本与 usage 一致。[热更新驱动](prefill-sync/check_hotapply.py) · [热更新记录](prefill-sync/hotapply.json)

从固定上游提交 `c7a1947` 和归档补丁重建 `after-dirb` 后，再应用本次补丁，即可还原实测候选。C4 的 319 个、SyncFree 的 320 个引擎文件在本地重建和实测主机上的聚合 SHA-256 完全匹配。补丁 SHA-256 为 `d82d848b075a587fa7219b54158d6b53bd8f0c859a72f9c39f4ea8e92adc2487`。8 次服务启动记录均确认权重、配置、GDN/attention kernel 和图桶选择，24 份角色日志无 traceback。[基线重建脚本](prepare_capacity_sources.py) · [启动记录](prefill-sync/launches.json)

从本仓库根目录可离线复算三份汇总。微基准只需 Python，两个端到端分析另需 NumPy。微基准、分波和泊松三份复算输出都与留存汇总逐字节一致。

```bash
cd doc/evaluations/2026-11-30-rsinfer-optimization/rsinfer-evaluation/4090d/validation
python bench_prefill_sync.py compare prefill-sync-micro-baseline.json prefill-sync-micro-candidate.json /tmp/prefill-micro.json
python summarize_scaling.py ablation prefill-sync/qa.json /tmp/prefill-qa.json \
  --arms '4096mixed+ov@after-dirb' '4096mixed+ov@syncfree'
python analyze_poisson.py prefill-sync/poisson-stress12.json --output /tmp/prefill-poisson.json
```

在备有 `env.sh`、`after-dirb/`、`qwen35-2b/`、`quality/arc.json` 和既有 CUDA 依赖的单卡实验主机上，以下命令重跑微基准和两个端到端矩阵。令 `VALIDATION` 指向本报告所在的绝对目录，`ROOT` 为实验根目录，`CANDIDATE` 为应用独立补丁后的源码绝对路径，`OUT` 为新的端到端输出目录。预先加载环境后，微基准分别在两个解释器中运行。实测的 PyTorch 版本为 `2.11.0+cu130`。[运行脚本](prefill-sync/run_e2e.sh) · [配置与日志审计](prefill-sync/audit_launches.py)

```bash
source "$ROOT/env.sh"
python "$VALIDATION/bench_prefill_sync.py" run "$ROOT" "$ROOT/after-dirb" /tmp/prefill-base.json --variant baseline
python "$VALIDATION/bench_prefill_sync.py" run "$ROOT" "$CANDIDATE" /tmp/prefill-new.json --variant candidate
python "$VALIDATION/bench_prefill_sync.py" compare /tmp/prefill-base.json /tmp/prefill-new.json /tmp/prefill-compare.json
bash "$VALIDATION/prefill-sync/run_e2e.sh" "$ROOT" "$CANDIDATE" "$OUT"
```
