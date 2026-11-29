# RSInfer 的 BF16 长短请求混合调度

在单张 RTX 4090 D 上跑完整 Qwen3.5-2B BF16 权重与真实 tokenizer。每波先发三个 64–128 输入 token 的短请求，各生成 96 token。随后在 180、280、380、480 ms 发四个 2048–3968 输入 token 的长请求，各生成 16 token。两轮反序运行，每次启动后预热两波，再测相同的八个种子。两类请求均使用贪心解码。吞吐以每波全部输出 token 数除以从首请求发出到末请求结束的时间，合并时按波次时长加权。基线使用 `c7a1947` 加此前的三项 CPU 调度改动。 [基线补丁](baseline.patch) · [压测脚本](run.py)

## Prefill token 预算

CUDA Graph 关闭，三个预算各测 16 波，共 336 个请求。144 个短请求都在首个长请求实际发出前收到首 token，且当时仍有输出尚未收到。客户端实测发出时间与计划的最大偏差为 1.25 ms。短请求最长停顿 p95 先取每条响应中最大的相邻 SSE token 间隔，再跨请求取 p95。

| 每步预算 | 短请求 token 间隔 p95 | 短请求最长停顿 p95 | 长请求 TTFT p95 | 输出吞吐 |
|---|---:|---:|---:|---:|
| 1024 | 35.4 ms | 628 ms | 343 ms | 126.4 tok/s |
| 2048 | 36.6 ms | 351 ms | 169 ms | 136.0 tok/s |
| 4096 | 38.5 ms | 268 ms | 152 ms | 138.7 tok/s |

4096 相对 1024 把最长停顿 p95 降低 57%，长请求 TTFT p95 降低 56%，输出吞吐提高 9.7%。4096 相对 2048 仍少停顿约 84 ms，两轮方向一致。吞吐差为 +2.7 tok/s，配对重采样 95% 区间为 −0.4 到 +6.0 tok/s。4096 能容纳本实验的单条最长 prompt，1024 会把每条长 prompt 拆成 2–4 步。prefill 优先可连续运行这些步骤，短请求就会跨多个步骤等不到输出。区间以重放种子为单位，同时保留同一种子在两轮中的所有请求与 token。 [逐请求数据](sweep.json) · [汇总与区间](sweep-summary.json)

## 2048 token 预算下插入 decode 步

候选策略在已有请求可 decode 时，每做一次 prefill 就让可运行请求做一次纯 decode。保持原有的 prefill 和 decode 执行路径，仅改变提交顺序。对照只改变调度策略，每版各跑 16 波、112 个请求。 [候选补丁](decode-interleave.patch)

| 2048 预算，CUDA Graph 关闭 | 短请求 token 间隔 p95 | 短请求最长停顿 p95 | 长请求 TTFT p95 | 输出吞吐 |
|---|---:|---:|---:|---:|
| Prefill 优先 | 36.1 ms | 399 ms | 177 ms | 133.8 tok/s |
| 每个 prefill 之后插入一次 decode | 73.1 ms | 106 ms | 270 ms | 135.7 tok/s |

短请求最长停顿 p95 减少 293 ms（73%，配对 95% 区间减少 226–312 ms）。两轮分别从 370 降到 107 ms、从 414 降到 105 ms。长请求 TTFT p95 代价为 92 ms（95% 区间增加 52–120 ms）。输出吞吐差为 +1.9 tok/s（95% 区间 −2.0 到 +6.1）。原本连在一起的 prefill 可能造成一次长停顿。插入 decode 后，短请求多次等待单个 prefill，因此整体 token 间隔 p95 上升。 [逐请求数据](policy.json) · [汇总与区间](policy-summary.json)

策略 A/B 有 5/48 个短请求与 6/64 个长请求的输出文本哈希不同。同样策略跨轮回放也有差异，基线为 2/24 个短请求与 1/32 个长请求，候选为 3/24 与 0/32。两版均是 BF16，批次组成和 prefill 分块边界随调度变化。本轮合成文本和哈希只能检查输出一致性，回答质量仍需用有标准答案的混合工作负载测量。

## 开启 CUDA Graph 的复测

| 配置 | 短请求 token 间隔 p95 | 短请求最长停顿 p95 | 长请求 TTFT p95 | 输出吞吐 |
|---|---:|---:|---:|---:|
| 2048，prefill 优先 | 13.9 ms | 352 ms | 157 ms | 278.9 tok/s |
| 2048，每个 prefill 之后插入一次 decode | 59.7 ms | 104 ms | 200 ms | 282.1 tok/s |
| 4096，prefill 优先 | 16.7 ms | 177 ms | 137 ms | 299.3 tok/s |

同预算下，插入 decode 将最长停顿 p95 降低 249 ms（71%，95% 区间减少 217–264 ms），长请求 TTFT p95 增加 43 ms（95% 区间增加 29–53 ms），输出吞吐差为 +3.2 tok/s（95% 区间 −2.1 到 +10.1）。开启 CUDA Graph 后，策略 A/B 有 5/48 个短请求和 1/64 个长请求的文本哈希不同。 [逐请求数据](graph.json) · [汇总与区间](graph-summary.json)

对这组 2K–4K prompt 混合到达负载，4096 是优先验证的配置。开启 CUDA Graph 时，它比 2048 基线高 7.3% 输出吞吐，长请求 TTFT p95 低 20 ms，短请求最长停顿 p95 约减半。若应用优先压低流式输出的最长停顿，2048 插入 decode 还能比 4096 少停约 73 ms，代价是长请求 TTFT p95 多 63 ms、输出吞吐低 5.7%。候选作为实验补丁保留。实验覆盖单卡、单调度域和固定的合成到达模式，持续负载、超过 4096 token 的提示词和回答质量仍需单独复测。

## 复现

在 RSInfer 实验目录中准备 `base/`、`after/` 两份源码。用 `c7a1947ec1505d41db4ead4bdea0eaaf5e03757a` 创建 `base/`，复制为 `after/` 并在其中执行 `git apply /path/to/baseline.patch`。将完整模型修订 `15852e8c16360a2fea060d615a32b45270f8a8fc` 放入 `qwen35-2b/`，权重 SHA-256 为 `aa33250c4fc64891ddfaba3a314fd9542ea371843c387178b425fbcc5ed680b1`。环境沿用单卡实验的 Python 3.12、PyTorch 2.11.0+cu130、Triton 3.6.0、FlashInfer 0.7.2。将 `run.py` 和 `analyze.py` 放在实验根目录，输出使用尚未创建的目录。 [环境脚本](../remote-env.sh) · [模型](https://huggingface.co/Qwen/Qwen3.5-2B)

```bash
source env.sh
mkdir -p output
python run.py . output/mixed-sweep --orders 1024,2048,4096 4096,2048,1024
python analyze.py output/mixed-sweep/data.json > output/mixed-sweep/summary.json
python run.py . output/mixed-policy --orders 2048,2048decode 2048decode,2048
python analyze.py output/mixed-policy/data.json > output/mixed-policy/summary.json
python run.py . output/mixed-graph --cuda-graph required --orders 2048,2048decode,4096 4096,2048decode,2048
python analyze.py output/mixed-graph/data.json > output/mixed-graph/summary.json
```
