# GDN 因果卷积有效块表实测

**本轮保留 SyncFree 的现有 worker 路径。** 2026-12-01 在 RTX 4090 D 上比较原矩形网格与按有效 8-token 块发射的紧凑网格。预先指定的 S1（3968、1、1、1）与 S2（2048、1、1、1）均未获得可重复的卷积时间改善。独立进程轮换输入、输出及状态后，紧凑网格的单层配对中位时间分别增加 0.26 和 0.13 µs。按预定条件停在内核初筛，整步延迟、客户端停顿和吞吐均无本轮 A/B 实测值。[方案](../GDN-CONV-BLOCK-TABLE-PLAN.md) · [实验门槛与环境](gdn-conv-blocks/protocol.json)

## 单次卷积的计时

从真实 Qwen3.5-2B 配置得到 6144 个卷积通道、宽度 4 和 18 层 GDN。在原始 8192 通道投影布局上取非连续 BF16 视图，采用确定性合成输入和权重，覆盖新行、带初始状态的行及打乱的物理槽。每种形状先分别预热两条路径 12 次，再做 16 组随机顺序及其反序。每组包含原网格、同一原网格的 A/A 对照、紧凑网格。还原状态和建表在计时区间之外，CUDA event 测单次发射。两臂均使用原 SyncFree 内核，源码树的 320 个文件与归档基线摘要一致。[驱动](bench_conv_blocks.py) · [原始事件与顺序](gdn-conv-blocks/kernel.json)

| 每行本步 token 数 | 原网格中位数，µs | 紧凑网格中位数，µs | 配对差值中位数，µs |
|---|---:|---:|---:|
| S1，3968 + 3 个单 token | 98.30 | 98.30 | 0.00 |
| S2，2048 + 3 个单 token | 24.58 | 24.08 | −1.02 |
| 4 行等长，每行 992 | 97.28 | 97.28 | 0.00 |
| 3968 + 7 个单 token | 98.30 | 98.30 | 0.00 |
| 3968 + 15 个单 token | 102.91 | 99.33 | −3.07 |
| 3968 + 31 个单 token | 198.66 | 98.30 | −100.35 |

S1 每层少发射 35,640 个空线程块，S2 少发射 18,360 个。单发 S1 与 S2 的原网格 A/A 配对差中位数均为 0。两种网格的配对差（紧凑减原网格）描述性 95% 区间分别是 [0.00, +0.99] 和 [−1.02, −0.93] µs。对每组正反顺序整体重采样 2000 次。区间只反映本轮 GPU 内测量的波动。13 种形状的输出及完整卷积状态均逐位一致，所有输出都已写入，未使用状态槽和输出两端的哨兵值均完好。[离线汇总](gdn-conv-blocks/kernel-summary.json) · [复算脚本](gdn-conv-blocks/summarize_kernel.py)

32 行的结果说明表查找可以在极端长短不均时胜过矩形网格。上一轮正式分波 QA 每波只有 7 条请求。泊松服务虽然设置了 32 行，但启用 Radix 且只配置 128 个 GDN 槽，按每个活动请求 5 槽计算，最多同时准入 25 条。客户端在途数还包含排队的请求，不能用它还原某个 worker 步的行长。[真实启动配置](prefill-sync/launches.json) · [准入计算](../../../../../../engine/core/state/alloc/radix.py)

## 独立进程复核

为检验首轮约 1 µs 的差值，另起进程、更换随机种子。每个 CUDA event 区间回放一张含 8 次卷积调用的图，以区间时间除以 8。测试了反复使用同一组缓冲区，以及依次使用 8 组独立输入、输出和状态两种情形；后者的数据工作集超过 72 MiB L2。每种情形采用 12 组随机顺序及其反序。此处图回放只用于排除 Python 提交空隙，实际模型的 mixed 步走 eager。差值单位为 µs/层，负值表示紧凑网格较快。[独立复测驱动](bench_conv_blocks_confirm.py) · [原始计时、分配尺寸和状态校验](gdn-conv-blocks/kernel-confirm.json)

| 形状 | 固定缓冲配对差 | 轮换缓冲配对差 | 轮换时原网格 → 紧凑网格的中位耗时 |
|---|---:|---:|---:|
| S1，4 行 | +0.38 | +0.26 | 108.16 → 108.54 |
| S2，4 行 | −0.90 | +0.13 | 56.38 → 56.45 |
| 3968 + 24 个单 token，25 行 | −46.98 | −35.20 | 145.09 → 109.95 |
| 3968 + 31 个单 token，32 行 | −85.89 | −73.60 | 184.32 → 110.72 |

另测从 SyncFree 原元数据包到追加卷积表后，每步一次的增量开销。S1 的 CPU 建表和打包多用 172.36 µs，S2 多用 84.44 µs；暖态 pinned H2D 的 host 提交分别多用 4.23 和 2.89 µs，对应设备事件差分别为 +3.33 和 +3.84 µs。CPU/GPU 可以重叠，这些分项应分别解读。补测的 5 种形状包括总 token 数 63/64/65、单行长度 63/64/65 以及一长加 24 短。两轮合计 **18/18 种布局的已定义卷积输出、完整状态和哨兵均通过逐位检查**。

在 25 行和 32 行极端混批上，轮换缓冲下的单层差值乘以 18 层，分别约为 0.63 和 1.32 ms；对应 CPU 建表打包增量约为 0.18 ms/步。这是单核计时的折算。25 行在原泊松配置的准入上界内，实际出现频率未知；32 行超出该配置的准入上限。这个结果不足以改变四行目标的初筛决定。

## 复现

以下命令在实验主机的 CUDA 环境中运行。`VALIDATION` 指向本报告所在目录，`SYNCFREE` 指向上轮已核验的 SyncFree 树，`CONFIG` 指向完整 2B 权重目录中的 `config.json`。`OUT` 为本次输出目录。计时期间独占 GPU，原始 JSON 含驱动及算子摘要、实际顺序与全部观测值。卷积实验仅需模型配置。归档配置 SHA-256 为 `ed1c1723241f23f7f4e23430759cbd7dcfb4103cbdfe052bfe7626b57c2615b4`，可设置 `CONFIG="$VALIDATION/gdn-conv-blocks/qwen35-2b.config.json"`。[实测配置](gdn-conv-blocks/qwen35-2b.config.json) · [模型固定修订](https://huggingface.co/Qwen/Qwen3.5-2B/blob/15852e8c16360a2fea060d615a32b45270f8a8fc/config.json)

```bash
python "$VALIDATION/bench_conv_blocks.py" --source "$SYNCFREE" --model-config "$CONFIG" --output "$OUT/kernel.json"
python "$VALIDATION/bench_conv_blocks_confirm.py" --source "$SYNCFREE" --model-config "$CONFIG" --output "$OUT/kernel-confirm.json"
python "$VALIDATION/gdn-conv-blocks/summarize_kernel.py" "$OUT/kernel.json"
```

首轮与独立复核的事件记录可以离线分析。从本报告所在目录运行以下命令即可复算首轮汇总和复核表中的四行配对差值。

```bash
python gdn-conv-blocks/summarize_kernel.py gdn-conv-blocks/kernel.json > /tmp/gdn-kernel-summary.json
cmp /tmp/gdn-kernel-summary.json gdn-conv-blocks/kernel-summary.json
python - <<'PYTHON'
import json
from pathlib import Path
from statistics import median

raw = json.loads(Path("gdn-conv-blocks/kernel-confirm.json").read_text())
for shape, modes in raw["timing"].items():
    for mode, measurement in modes.items():
        delta = median(row["us"]["compact"] - row["us"]["dense"] for row in measurement["records"])
        assert delta == measurement["paired_delta_us"]["compact"]["median"]
        print(shape, mode, f"{delta:+.2f} µs")
PYTHON
```
