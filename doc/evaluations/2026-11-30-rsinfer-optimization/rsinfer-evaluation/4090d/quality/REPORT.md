# RSInfer FP8 Prefill MLP 的真实权重质量对照

在 4090 D 上用完整的 Qwen3.5-2B 真实权重做复测。固定真实 tokenizer、样本、每波八条请求的顺序、贪心解码及八个生成 token。两版只切换 prefill MLP 是否采用按张量缩放的 FP8。四轮顺序为 BF16、FP8、FP8、BF16，各版本自身两轮的选项预测完全一致。模型版本为 `15852e8c16360a2fea060d615a32b45270f8a8fc`，权重 SHA-256 为 `aa33250c4fc64891ddfaba3a314fd9542ea371843c387178b425fbcc5ed680b1`。 [模型](https://huggingface.co/Qwen/Qwen3.5-2B)

| 负载 | BF16 → FP8 正确数 | 配对正确率差 | 两对运行的输出吞吐变化 |
|---|---:|---:|---:|
| ARC-Challenge 四选一，固定种子抽取 256 题，中位 86 输入 token | 204 → 202 | −0.78 个百分点，配对分波 bootstrap 95% 区间 −2.73 到 +1.17 | +3.5% / +9.7% |
| 合成记录检索，64 题，每题 2359 输入 token | 64 → 64 | 0 个百分点 | −12.2% / −7.9% |

ARC 有 11 道题的选项变化，其中 5 道由对变错，3 道由错变对，3 道换成另一个错误选项。无效答案为零。置信区间按八题一波重采样，以保留同时量化的请求之间可能存在的相关性。64 道检索题在两版均满分，区分质量差异的能力有限。两项任务均使用模型的非思考聊天模板，且由同一个固定批次 HTTP 接口发起。 [ARC-Challenge](https://huggingface.co/datasets/allenai/ai2_arc) · [逐题数据](results.json) · [汇总](summary.json)

ARC 的 TTFT p50 在两对运行中分别从 64.70 升至 72.00 ms、从 64.65 升至 66.48 ms。检索组分别从 582.24 升至 647.81 ms、从 577.49 升至 630.05 ms。真实权重长输入组同时出现吞吐下降和 TTFT 上升，四层随机权重上的加速未迁移到该模型和负载。模型几何和负载均不同，速度差的具体来源尚未通过算子拆解归因。这个 FP8 原型适合继续作为实验候选。若要声称达到质量等效，需要按应用事先指定容差，再用足以约束该容差的质量样本复测。

InfraRSI §2.1 与 §2.2 讨论的是训练。论文要求事先固定允许的精度模式和损失容差，并独立复测速度，也记录了越过精度约束或导致训练损失恶化的试验。这里沿用固定工作量和配对复测的设计，以标准答案衡量推理质量。本轮没有事先设定质量等效容差，因此报告观察到的差值和区间。 [InfraRSI v1](https://arxiv.org/pdf/2611.11558v1)

## 复现

复用固定波次实验的 `mlp-base`、`mlp-after`、`env.sh` 和更新后的 `fixed_ab.py`。将公开 checkpoint 按上述版本下载到 `qwen35-2b/`。将本目录的 `run.py` 与 `arc.json` 放到服务实验根目录的 `quality/` 下。

```bash
source env.sh
python quality/run.py . quality/arc.json output/quality-full.json --tag qfull-new
python quality/run.py . quality/arc.json output/quality-full.json --summarize
```
