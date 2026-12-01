# RSInfer 方案三：`control apply` 在线热切与静态检查/规划加速方案

本文档基于 `mechanisms-raw.json` 实测分段数据与 `engine/` 控制面源码审计，制定 **RSInfer 控制面热更新（`control check` / `control apply --dry-run` / `control apply --config` / `control apply --source`）加速方案**。

核心设计约束（遵循 `AGENTS.md` 与 `engine/framework.toml`）：
- **零框架本体改动**：全部优化限制在非框架本体的控制面单元与共用库（`core.manifest`、`core.deps`、`core.sourcetree`），**不触碰 `engine/framework.toml` 列出的 `core.change` / `core.control` 等框架本体**；改动本身可直接热应用到运行中的引擎，不要求重启引擎。
- **100% 语义等价**：静态检查错误/警告集合、影响分析 `ActionPlan`（含 `notes`、阶梯层级、`live_only` 判定）必须与原版逐项一致。

---

## 1. 现状与瓶颈实测拆解

在单卡 RTX 4090 D 完整 Qwen3.5-2B 服务上，对 `policy.mixed_chunk` 仅改一个 live 布尔键（未改动任何源码文件），实测 `mechanisms-raw.json` 阶段耗时如下：

| 场景 | 命令端到端耗时 | `check+plan` | `prepare` | `pause` | `execute` | `commit` | CLI 启动 + IPC |
|---|---:|---:|---:|---:|---:|---:|---:|
| 空闲切换 1 | 4.412 s | **3.302 s (74.8%)** | 0.016 s | 0.011 s | 0.046 s | 0.683 s | ~0.35 s |
| 空闲切换 2 | 5.004 s | **3.509 s (70.1%)** | 0.015 s | 0.012 s | 0.047 s | 0.594 s | ~0.83 s |
| 带流切换（关→开） | 5.204 s | **3.585 s (68.9%)** | 0.105 s | 0.018 s | 0.536 s | 0.580 s | ~0.38 s |
| 带流切换（开→关） | 4.392 s | **3.279 s (74.7%)** | 0.032 s | 0.054 s | 0.034 s | 0.638 s | ~0.36 s |

### 根因定位（源码实锤）
`check+plan` 占总耗时 **69%–75%**（3.28–3.59 秒），全部浪费在**即使零文件变更也重复执行三次全量源码树解析**：

1. **第 1 次全量扫描 + 全量 AST 解析（`engine/core/manifest/unit.py` + `checks.py`）**：
   - `Checker.check(inp)` 每次调用 `check_tree(root, inp.new.topology, self._framework)`。
   - `check_tree` **根本不读取 `inp.new.config`**（其输出完全是 `(files, topology)` 的纯函数），但每次 `--config` 变更依然遍历整个 296 文件源码树、加载全部 `unit.toml`，并对全部 ~250 个 `.py` 文件执行 `ast.parse()` 及 6 项静态检查。
2. **第 2、3 次全量扫描（`engine/core/deps/unit.py`）**：
   - `Planner.plan(inp)` 每次分别对 `inp.new.files` 和 `inp.base.files` 各调用一次 `read_tree(...)`——即便 `inp.new.files == inp.base.files`，仍重复扫描目录并重新解析全部 `unit.toml` 两遍。
3. **第 2、3 次全量 AST 解析（`engine/core/deps/planner.py:176-177`）**：
   - `_Planner.__init__` 无条件构造：
     ```python
     self.new_graph = ImportGraph(w.new_tree.modules)
     self.base_graph = ImportGraph(w.base_tree.modules)
     ```
   - 经全文件检索，`new_graph` 与 `base_graph` **仅在两处使用**（`code_changed` 第 193 行与 `stageable` 第 200 行），且均与 `self.changed`（发生改动的模块集合）做交集。
   - 当 `self.changed` 为空（所有纯 `--config` 变更、纯拓扑变更、仅改 `unit.toml` 的变更）时，这两棵 `ImportGraph` **对 ~500 个 Python 文件做完整 AST 解析的结果 100% 是死代码**，从未起到任何作用。

---

## 2. 优化设计（分三层，全部在非框架单元完成）

### 2.1 改动范围（均不在 `engine/framework.toml` 内）
- `engine/core/manifest/unit.py`（`core.manifest` 单元）
- `engine/core/deps/unit.py`、`engine/core/deps/planner.py`（`core.deps` 单元）
- `engine/core/sourcetree.py`（`core.manifest` 与 `core.deps` 共用库）
- 新增/扩展单元测试：`tests/units/core/test_manifest.py`、`tests/units/core/test_deps.py`

### 2.2 优化 1：`core.manifest` 静态检查结果缓存（`Checker`）
- **键设计**：以 `(files_key, topology_key)` 作为纯函数缓存键：
  - `files_key = tuple(sorted(inp.new.files.items()))`（或对已排序 `(path, sha256)` 做稳定摘要，避免持有大对象）；
  - `topology_key = msgspec.json.encode(inp.new.topology)`（`None` 时用 `b""`）。
- **缓存策略**：在 `Checker` 实例内维护小容量有界 LRU（例如 `maxsize = 8`），存储不可变副本 `(tuple(errors), tuple(warnings))`。
- **正确性保证**：
  - `check_tree(root, topology, framework)` 仅依赖快照文件内容、拓扑与进程内不变的 `self._framework`（若 `engine/framework.toml` 变化，`files_key` 自动变化）；
  - 每次命中返回新列表拷贝，避免调用方修改污染缓存；
  - 当 `core.manifest` 单元本身被热重载时，新 `Checker` 实例自动从空缓存开始，不存在跨版本陈旧缓存。
- **预期效果**：纯 `--config` 变更及连续 `check` / `apply`（源码未变时），`Checker.check` 从 **~1.2–1.6 s → < 1 ms**。

### 2.3 优化 2：`core.deps` 惰性 `ImportGraph` + 同树复用 + `Tree` 缓存
1. **`_Planner` 惰性构造 `ImportGraph`（`engine/core/deps/planner.py`）**：
   - 将 `self.new_graph` / `self.base_graph` 改为惰性属性（`_new_graph: ImportGraph | None = None`、`_base_graph: ImportGraph | None = None`）；
   - 在 `code_changed(uid)` 与 `stageable(uid)` 中先短路判断 `if not self.changed: return False`（`stageable` 直接 `return True`）；
   - 仅当确实存在改动模块（`self.changed` 非空）且有单元 manifest 未变需判断传递依赖时，才按需构造 `ImportGraph`；
   - 当 `w.new_tree is w.base_tree`（源码文件未变）时，两图天然同一对象。
2. **`Planner` 复用同文件树与 `Tree` 缓存（`engine/core/deps/unit.py`）**：
   - 在 `Planner` 实例内维护有界 LRU（`maxsize = 4`），按 `files_key` 缓存已读取的 `Tree`（注意 `Tree` 中保存的 `Path` 指向快照目录，因此需同时校验 `root.is_dir()` 仍在有效快照目录内，或将 `Tree` 缓存与 `self._host.analysing()` 配合：若快照仍存在则直接复用，不存在则重建）；
   - 当 `inp.new.files == inp.base.files` 时，`base_tree = new_tree`，彻底避免重复调用 `analysing()` 与 `read_tree()`。
- **预期效果**：纯 `--config` 变更时，`Planner.plan` 从 **~1.8–2.1 s → ~5–20 ms**（仅剩向运行中进程发一次并行的 `Introspect()` RPC + 纯内存配置比对）。

### 2.4 优化 3（可选增量增益）：单文件代码热改的按内容哈希 AST/Import 缓存
- **场景**：RSInfer 的日常热改开发通常是改 1–2 个 `.py` 文件后执行 `control apply --source .`。
- **做法**：在 `core.manifest.checks` 与 `core.deps` 中，对按文件粒度的静态分析中间产物（或 `ImportGraph` 中每个模块由 `imports_of(path)` 提取的 `frozenset[str]`）按 `(module_name, content_sha256)` 做进程内有界 LRU 缓存（例如 `maxsize = 2048`）。
- **收益**：改动 1 个 Python 文件时，其余 ~249 个未改动文件的 AST 与 import 集合全部命中缓存，使 `control apply --source` 的 `check+plan` 也能从 **~3.5 s 降到 ~0.1–0.2 s**（>15× 提速）。
- **边界**：不修改 `unit/runtime/imports.py`（属于 `framework.toml` 的 `unit.runtime`），只在 `core.manifest` 和 `core.deps` 侧包装调用。

---

## 3. 预期收益与剩余耗时边界（诚实拆分）

实施优化 1 + 2 + 3 后，各阶段耗时预期变化如下：

| 阶段 | 优化前实测 | 优化后预期 | 归属 |
|---|---:|---:|---|
| **`check+plan`（live/config 变更）** | **3.28 – 3.59 s** | **< 0.03 s（~100× 提速）** | 本方案优化目标（非框架单元） |
| **`check+plan`（改 1 个 `.py` 文件）** | **~3.5 s** | **~0.1 – 0.2 s（~20× 提速）** | 本方案优化目标（非框架单元） |
| `control check` / `apply --dry-run`（服务端） | ~1.5 – 3.5 s | **< 0.03 s** | 本方案优化目标 |
| `prepare + pause + execute`（空闲 live 切换） | ~0.07 s | ~0.07 s | 框架本体 `core.change`（不动） |
| `commit` | **0.58 – 0.68 s** | **0.58 – 0.68 s** | 框架本体 `core.change`（本阶段不动） |
| CLI Python 进程启动 | ~0.35 s | ~0.35 s | `deploy/rsinfer.py` 客户端冷启动 |
| **CLI 端到端总耗时（空闲 live 切换）** | **4.41 – 5.00 s** | **~1.0 – 1.1 s（减少 ~3.4 s，−75%+）** | |

> **关于 `commit`（~0.6 s）与 CLI 启动（~0.35 s）的说明**：
> - `commit` 发生在 `engine/core/change/`（属于 `framework.toml` 框架本体，可能涉及事件日志落盘或参与方确认间隔），按 `AGENTS.md` 规范不在本阶段顺手改动框架本体；
> - 若后续确实需要将**单次 live 切换端到端压到 < 0.2 s**，可另起独立阶段先 profile `core.change` 的 `_commit()` 确认 0.6 s 来源，再评估最小框架补丁（需同步跑 `tests/framework/` 与 TLA+ formal 回归）。

---

## 4. 验证与评测方案

### 4.1 正确性与等价性验证（本地 CPU + 4090 D）
1. **静态检查与回归套件**：
   - `uv run pyright` 0 errors；
   - `uv run --extra cpu pytest tests/units/core tests/scenarios -q` 全部通过（确保不影响 `core.manifest`、`core.deps` 全部 9 个场景与控制面规则）。
2. **新增单元测试**（`tests/units/core/test_manifest.py`、`test_deps.py`）：
   - 缓存命中与失效：相同 `(files, topology)` 二次检查命中缓存、修改任意文件内容或拓扑后立即失效并检出新错误；
   - 惰性 `ImportGraph`：纯 config 变更不触发 `ImportGraph` 构造，且输出 `ActionPlan` 与强制建图版**逐字段一致**；
   - 增量单文件改动的模块导入缓存：修改 1 个模块并新增跨单元 import / 语法错误时准确检出，不返回陈旧结果；
   - 缓存隔离：修改返回诊断列表不会污染后续缓存读取。
3. **验证自身可热更新**：在运行中的引擎上执行 `control apply --source . --dry-run`，确认变更计划**仅重载控制面单元 `core.manifest` / `core.deps`，不触发 `escalate.restart_engine`**。

### 4.2 性能 A/B 验证（单卡 4090 D，完整 Qwen3.5-2B）
沿用 `rsinfer-evaluation/4090d/validation/test_mechanisms.py` 的热切验证脚本，反序对照基线（`after-dirb`）与优化版（`after-dirb + control-apply-fast.patch`）：
- **对照组 1（空闲 `control apply --config` 往返各 5 次）**：对比 `timings_s["check+plan"]` 与 CLI 端到端 wall time（中位数、p95、最大值）；
- **对照组 2（带流 `policy.mixed_chunk` 双向热切）**：复用原 `test_mechanisms.py`，验证 382 条探针零失败、PID/CUDA Graph 不变、同时记录 `check+plan` 降幅与端到端 wall time；
- **对照组 3（单文件源码热改 `apply --dry-run` 5 次）**：修改 `policies/prefill_first/unit.py` 注释后测 `check+plan` 耗时对比。

---

## 5. 交付产物规划

- 独立补丁：`rsinfer-evaluation/4090d/control-apply-fast.patch`
- 评测脚本与原始数据：`rsinfer-evaluation/4090d/validation/bench_control_apply.py`、`control-apply-ab.json`、`control-apply-summary.json`
- 评估报告：`rsinfer-evaluation/4090d/validation/CONTROL-APPLY-REPORT.md`（同步更新 `EXPERIMENT-RECORDS.md` 与 `HANDOFF.md`）
