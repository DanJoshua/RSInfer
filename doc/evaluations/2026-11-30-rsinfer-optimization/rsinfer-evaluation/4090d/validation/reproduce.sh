#!/usr/bin/env bash
# Run inside the existing 4090 D experiment environment, with validation/ next to env.sh.
set -eo pipefail
scripts=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$scripts/.." && pwd)
source "$root/env.sh"
mkdir -p "$root/output"
out=$(mktemp -d "$root/output/validation-XXXXXXXX")
echo "Results: $out"
exec 9>"$root/validation/gpu.lock"
flock -x 9

# A fresh pytest process per file releases CUDA allocations before the next fixture is built.
# Reuse the four-layer fixture that the overlap suite produces in its private temp directory.
(
    cd "$root/after-dirb"
    export PYTHONPATH=engine:.
    fixture=$(mktemp -d "$out/overlap-fixture-XXXXXXXX")
    trap 'rm -rf -- "$fixture"' EXIT
    python -m pytest -v tests/gpu/test_cuda_graph.py
    python -m pytest -v tests/gpu/test_qwen38_overlap.py --basetemp="$fixture"
    export QWEN38_MODEL="$fixture/ckpt0"
    test -s "$QWEN38_MODEL/model.safetensors.index.json"
    python -m pytest -v tests/gpu/test_prefix_cache.py
    python -m pytest -v tests/gpu/test_real_kernels.py
) 2>&1 | tee "$out/gpu-regression.log"

python "$scripts/test_mechanisms.py" "$root" "$out/mechanisms" 2>&1 | tee "$out/mechanism-run.log"
python "$root/run_mixed_qa.py" "$root" "$out/sync" --cuda-graph required --waves 8 --warmup 2 \
    --orders 4096mixed@after-mixed,4096mixed@after-dirb 4096mixed@after-dirb,4096mixed@after-mixed
cp "$out/sync/data.json" "$out/dirb-sync-ab.json"
python "$scripts/summarize_scaling.py" ablation "$out/dirb-sync-ab.json" "$out/dirb-sync-summary.json"
python "$scripts/run_scaling.py" "$root" "$out/scaling"
python "$scripts/summarize_scaling.py" scaling "$out/scaling/scaling.json" "$out/scaling-summary.json"
python "$scripts/run_scaling.py" "$root" "$out/scaling-160" --levels 32 --gdn-slots 160
cp "$out/scaling-160/scaling.json" "$out/scaling-32-slots160.json"
python "$scripts/summarize_scaling.py" scaling "$out/scaling-32-slots160.json" "$out/scaling-32-slots160-summary.json"
for load in medium high; do
    python "$scripts/run_poisson.py" "$root" "$out" --load "$load"
done
python "$scripts/analyze_poisson.py" "$out/poisson-medium.json" "$out/poisson-high.json" --attach-logs --output "$out/poisson-summary.json"
python "$scripts/run_poisson.py" "$root" "$out" --load stress12
python "$scripts/analyze_poisson.py" "$out/poisson-stress12.json" --attach-logs --output "$out/poisson-stress12-summary.json"
nvidia-smi --query-gpu=name,memory.used,memory.free --format=csv
python - "$out/mechanisms/mechanisms-summary.json" <<'PY'
import json
from pathlib import Path
import sys

result = json.loads(Path(sys.argv[1]).read_text())
checks = {k: v for k, v in result["checks"].items() if k != "switches"}
for switch, row in zip(("on", "off"), result["switch_checks"], strict=True):
    checks.update({f"live_{switch}.{k}": passed for k, passed in row.items()})
checks.update({f"worker.{k}": passed for k, passed in result["mixed_worker_state"]["checks"].items()})
checks["idle_commits"] = result["idle_switch_status"] == ["committed", "committed"]
failed = [name for name, passed in checks.items() if not passed]
print("Mechanism acceptance criteria missed:", ", ".join(failed) if failed else "none")
PY
