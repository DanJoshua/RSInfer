# RSInfer 方案二：消除 Prefill / Mixed 步隐式 GPU→CPU 同步与 Host 准备瓶颈方案

本文档基于单卡 RTX 4090 D 实测剖析与 `engine/` 源码审计，制定 **Prefill / Mixed 执行路径去同步与 Host 准备优化方案**。

核心设计约束（遵循 `AGENTS.md` 与 `engine/framework.toml`）：
- **零框架本体改动**：全部改动落在非框架本体的 worker 单元（`layers.gdn`、`layers.attn`、`kernels.triton`、`kernels.reference`、`executors.pytorch`），不触碰 `engine/framework.toml`；
- **100% 数值无损**：保持完整 BF16 精度与原有 Triton / FlashInfer 算子数学计算不变，逐 token 输出一致。

---

## 1. 现状与瓶颈实测剖析（4090 D，完整 Qwen3.5-2B BF16）

在单卡 RTX 4090 D 上使用完整 Qwen3.5-2B（BF16、CUDA Graph `required`），模拟 `sched.overlap=true`（`depth=2`）下连续提交两步混合步——Step 1（3968 prefill + 3 decode，`dev = 103.99 ms`）后立即提交 Step 2（2048 prefill + 3 decode，`dev = 50.68 ms`），实测 worker host 耗时与同步阻塞如下：

| 观测项 | Step 1（空闲提交） | Step 2（重叠提交于 Step 1 之后） | 根因 |
|---|---:|---:|---|
| `executor.submit` host 总耗时 | 31.66 ms（热态 25.88 ms） | **96.14 ms** | Step 2 在第 0 层被强制 GPU→CPU 同步卡死 |
| `prepare_chunk_indices` 首次耗时 | 0.82 ms | **70.90 ms** | `index.py:25` 对 GPU 张量 `cu_seqlens` 调用 `.tolist()` 触发 `cudaStreamSynchronize()` |
| `prepare_chunk_indices` 单步调用次数 | 36 次 | 36 次 | 18 层 GDN ×（`chunk.py` + `chunk_o.py`） |
| 18 层 GDN 总 host 启动耗时（热态） | 18.14 ms（占前向 host 70%） | 同左 | 含每层 `chunk_offsets` GPU kernel 与 `tensor_cache` 查找 |
| `PagedAttnBackend.prepare`（prefill/mixed） | 0.49–0.53 ms | 同左 | 3× `on_device()`（`pin_memory()` + 临时 GPU tensor）+ Python 循环 `torch.cat` |
| `GDNAttnBackend.prepare`（prefill/mixed） | 0.22–0.24 ms | 同左 | 3× `on_device()` + `torch.cat([zeros, cumsum])` + `prefix > 0` |

### 为什么这处 70.90 ms 隐式同步伤害端到端 TTFT 与长尾停顿？
在 `sched.overlap=true` 下，`core/worker/unit.py` 是单线程事件循环：
1. Step 1（~104 ms）刚入队，worker 立即收到 Step 2 并调用 `executor.submit(Step 2)`；
2. Step 2 在第 0 层 GDN 的 `chunk_gated_delta_rule` 内撞上 `prepare_chunk_indices(cu_seqlens, 64)` 的 `.tolist()`，**worker 主线程被 `cudaStreamSynchronize()` 死等 70.90 ms** 直到 Step 1 的全部 kernel 跑完；
3. 此时 Step 1 的采样结果其实已经在 GPU 算完，但 worker 主线程**仍陷在 `submit(Step 2)` 剩余 23 层的 Python 启动中（再多 ~25 ms）**，无法返回主循环执行 `_finish_ready()` 和回传 `Sampled`；
4. 结果：Step 1 的长请求首 token（TTFT）与同批所有短请求流式 token 被额外推迟 **~25 ms**，且 Step 2 的第 1–23 层直到 Step 1 结束后才入队，实质上破坏了连续 prefill/mixed 步的重叠流水线。

---

## 2. 优化设计（三项正交改动，按收益排序）

### 2.1 优化 1（核心）：在 CPU 预计算 GDN `chunk_indices` 与 `chunk_offsets`，彻底消灭隐式 `.tolist()` 同步

**关键发现**：
- `engine/kernels/triton/fla/chunk.py:133` 的 `chunk_gated_delta_rule()` **原本就支持可选参数 `chunk_indices` 与 `chunk_offsets`**；
- 但 `engine/kernels/triton/ops.py:73` 的包装函数未透传这两个参数，导致每步必定落入 `prepare_chunk_indices(cu_seqlens, 64)`（`.tolist()` 同步）与 `prepare_chunk_offsets(cu_seqlens, 64)`（GPU kernel）。

**实现设计**：
1. **向后兼容扩展 `gdn.chunk_delta_rule@1` 签名**：
   - `engine/kernels/triton/ops.py` 与 `engine/kernels/reference/ops.py` 的 `chunk_gated_delta_rule(...)` 末尾增加可选默认参数：
     ```python
     chunk_indices: torch.Tensor | None = None,
     chunk_offsets: torch.Tensor | None = None,
     o_chunk_indices: torch.Tensor | None = None,
     ```
   - `kernels/reference/ops.py` 忽略这三个可选参数（保持参照实现与既有单测 100% 兼容）；
   - `kernels/triton/ops.py` 将其透传给 `_chunk_gated_delta_rule(...)`。
2. **修复 `T < 64` 短批次的 `chunk_fwd_o` 块大小边界（关键防坑）**：
   - 经代码审计，`engine/kernels/triton/fla/chunk_o.py:143` 使用 `BT = min(64, max(16, triton.next_power_of_2(T)))`；
   - 当总 token 数 `T >= 64` 时，`BT == 64 == CHUNK_SIZE`，`o_chunk_indices` 与 `chunk_indices` 完全一致；
   - 当 `T < 64`（例如单条 30-token 短 prompt）时，`BT = 32` 而 `CHUNK_SIZE = 64`，若直接复用 `chunk_size=64` 的 `chunk_indices` 会导致 `chunk_fwd_o` 漏算尾部 token；
   - 因此在 `engine/kernels/triton/fla/chunk.py` 中允许显式传入 `o_chunk_indices`（若未传且 `T < CHUNK_SIZE` 则不复用 `chunk_indices`），同时在 CPU 上按 `BT = min(64, max(16, next_pow2(T)))` 直接构造 `o_chunk_indices`（仅 3 行纯整数循环），保证 **任意 `T >= 1` 零 GPU→CPU 同步且数值 100% 精确**。
3. **`GDNAttnBackend.prepare` 在 CPU 构造全部元数据并用预分配 pinned staging 异步上传（`engine/layers/gdn/unit.py`）**：
   - 在 `prepare()` 的 prefill/mixed 分支，利用已知的 CPU 列表 `extend_seq_lens_cpu` 与 `positions`：
     - 用纯 Python / `array` 计算 `query_start_loc`、`has_initial_state`、`mamba_cache_indices`（直接查 `batch.ids(KIND)`）、`chunk_offsets`（`[0, cumsum(cdiv(n, 64))]`）、`chunk_indices`（`[(seq_idx, c) ...]`）以及 `T < 64` 时的 `o_chunk_indices`；
     - 写入预分配 8 槽 pinned staging ring buffer，执行异步 `to(device, non_blocking=True)`，挂到 `Metadata`；
     - 在 18 层 `forward()` 中复用同一份 `m.chunk_indices` / `m.chunk_offsets` / `m.o_chunk_indices`，传入 `gdn.chunk_delta_rule@1`。
   - **额外收益**：消除 18 层 × `prepare_chunk_offsets` 的 GPU kernel 启动与 36 次 `tensor_cache` 查找，同时消除 `GDNAttnBackend.prepare` 的 3 次 `pin_memory()`。

### 2.2 优化 2：`PagedAttnBackend.prepare` 在 Prefill / Mixed 路径的 Pinned Staging 与 `out_cache_loc` 融合
- **现状**（`engine/layers/attn/paged.py:136-151`）：
  - 每次 prefill / mixed 步仍调用 3 次 `on_device()`（3 次 `pin_memory()` + 3 次临时 GPU 分配）；
  - 当包含多条请求（所有 `mixed` 步）时，执行 Python 循环拼接：
    ```python
    out_cache_loc = torch.cat([req_to_token[r, p:p + n]
                               for r, p, n in zip(rows, prefix, extend, strict=True)]).to(torch.int64)
    ```
    （对 `B` 条请求产生 `B` 次切片 + `torch.cat` + `int32→int64` cast）。
- **设计**：
  1. 复用 8 槽 pinned staging ring buffer 填充 `req_pool_indices`、`lengths`、`kv_indptr`、`qo_indptr`，消除 3 次 `pin_memory()`；
  2. 在 `engine/kernels/triton/kv_indices.py`（`create_flashinfer_kv_indices_triton`）中增加可选的 extend `out_cache_loc` 写出模式（或轻量并行 Triton 核：每行按 `prefix[pid] .. prefix[pid] + extend[pid]` 将 `req_to_token` 直接写出到 `out_cache_loc[qo_indptr[pid] + offset]`，类型为 `int64`），把 Python 循环 `torch.cat + cast` 合并为 **单次 kernel 启动**（同时保留参照实现回退路径）。

### 2.3 优化 3：`PyTorchExecutor._run` 在 Prefill / Mixed 路径的 Pinned Staging 复用
- **现状**（`engine/executors/pytorch/unit.py:303-325`）：
  - 当 `len(rows) > 1`（所有 `mixed` 步）时，`nt_p0 = on_device(torch.tensor([num_tokens, positions], ...))` 触发 1 次 `pin_memory()`；
  - 当 `sample_at is not None`（chunked prefill 混批时跳过未完结 prefill 行）时，`last_index = on_device(last, device)` 再触发 1 次 `pin_memory()`。
- **设计**：复用已有的 8 槽 pinned ring buffer（类似 decode 路径的 `_dec_h2d_pin`），将 `num_tokens`、`positions`、`last_index` 全部走预分配 pinned staging 异步 H2D，消除 prefill/mixed 步内全部临时 `pin_memory()` 分配。

---

## 3. 预期收益与适用场景

| 指标 | 优化前实测（4090 D） | 预期改善 |
|---|---|---|
| 重叠 prefill/mixed 步的 `executor.submit` host 阻塞 | **96.14 ms**（其中 70.90 ms 为 `.tolist()` 死等） | **降至 ~20–25 ms（消除全部 ~71 ms 同步阻塞）** |
| 连续 prefill/mixed 步场景下前一步完成结果的回传延迟 | 被后一步同步+排队拖延 **~25 ms** | **消除 ~20–25 ms 尾延迟气泡**（直接惠及长请求 TTFT 与混批短请求停顿） |
| 单步 prefill/mixed 临时 `pin_memory()` 分配次数 | 7–8 次/步 | **0 次/步** |
| 适用场景 | 开启 `sched.overlap=true` 且频繁出现连续 prefill/mixed 步的中高并发负载（如多条长请求连续到达或超 4K 分块 prefill） | 单卡与多卡 DP 通用，全 BF16 零精度损失 |

> **诚实预期界定**：本方案优化的是**步间重叠阻塞与 host/prepare 路径**，不改变单步 prefill 的 GPU GEMM / FlashInfer / GDN 计算量。因此在**单条串行 prefill（无前序在途步）**时提速极小（仅省 ~1 ms host 准备）；收益主要体现在 **高并发连续 prefill / mixed + `sched.overlap=true`** 的长请求 TTFT p95/p99、短请求最大停顿及高负载排队稳定性上。

---

## 4. 验证与评测方案

### 4.1 正确性与边界验证
1. **短/长全长度数值逐位校验（4090 D，真实 Qwen3.5-2B BF16）**：
   - 覆盖 `T < 16`（如 `[7]`、`[5, 1, 1]`）、`16 <= T < 64`（如 `[30, 1, 1]`）、`T == 64`、`T > 64`（如 `[2048, 1, 1, 1]`、`[3968, 1, 1, 1]`）与 chunked prefill 跨块边界；
   - 断言改后与改前在所有形状下的 logits / 采样 token **逐位完全一致**。
2. **零同步硬断言（PyTorch CUDA Sync Debug Mode）**：
   - 在 worker 单测脚本中开启 `torch.cuda.set_sync_debug_mode("error")`（在 `executor.submit` 执行区间内开启），**以运行时硬断言证明整个 prefill/mixed `submit()` 期间发生 0 次隐式 GPU→CPU 同步**！
3. **回归套件**：
   - 本地 `pyright` 0 errors；
   - 4090 D 跑官方 `tests/gpu/test_real_kernels.py`、`test_prefix_cache.py`、`test_qwen38_overlap.py`、`test_cuda_graph.py` 全部通过。

### 4.2 性能 A/B 验证（单卡 4090 D，完整 Qwen3.5-2B BF16，CUDA Graph `required`）
1. **Worker 重叠微基准**：复测 `s1 (3968+3)` + `s2 (2048+3)` 重叠提交，核对 `s2` host 耗时（预期从 96.14 ms 降至 ~22 ms）以及 `s1` 结果可回传时刻提前量。
2. **端到端反序 A/B（`C4` vs `C4 + SyncFree`）**：
   - **负载 A（连续分块混合高重叠加压）**：复用 `run_mixed_qa.py`（ARC-Challenge + 2.5K–5.1K 检索，`overlap=true`，反序 2 轮 × 8 波），对比长请求 TTFT p50/p95、短请求最长停顿 p95 与吞吐；
   - **负载 B（12 req/s 持续泊松流）**：复用 `validation/run_poisson.py --load stress12`（反序 2 轮，4,300 条请求），对比长请求 TTFT p95/p99、短请求最长停顿 p95/p99、>150 ms 违约率与可见答案正确率。

---

## 5. 交付产物规划

- 独立补丁：`rsinfer-evaluation/4090d/prefill-mixed-sync-free.patch`
- 同步零阻塞验证与微基准脚本：`rsinfer-evaluation/4090d/validation/bench_prefill_sync.py`
- 端到端反序 A/B 数据与报告：`rsinfer-evaluation/4090d/validation/PREFILL-SYNC-REPORT.md`（同步更新 `EXPERIMENT-RECORDS.md` 与 `HANDOFF.md`）
