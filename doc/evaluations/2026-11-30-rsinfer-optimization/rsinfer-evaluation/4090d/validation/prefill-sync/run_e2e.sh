#!/usr/bin/env bash
# Run on the single-GPU experiment host with its existing model, C4 tree and env.sh.
# Arguments: experiment root, patched source directory, fresh output directory.
set -eo pipefail
experiment_root=$(realpath "${1:?experiment root}")
candidate=$(realpath "${2:?patched source}")
output=$(realpath -m "${3:?fresh output directory}")
validation=$(cd "$(dirname "$0")/.." && pwd)
test -f "$candidate/engine/framework.toml"
source "$experiment_root/env.sh"
mkdir "$output"
inputs="$output/inputs"
mkdir "$inputs"
ln -s "$experiment_root/after-dirb" "$inputs/after-dirb"
ln -s "$candidate" "$inputs/syncfree"
ln -s "$experiment_root/quality" "$inputs/quality"
ln -s "$experiment_root/qwen35-2b" "$inputs/qwen35-2b"
baseline_arm='4096mixed+ov@after-dirb'
candidate_arm='4096mixed+ov@syncfree'
(
    flock -x 9
    python -u "$validation/../mixed/run_mixed_qa.py" "$inputs" "$output/qa-runs" \
        --orders "$baseline_arm,$candidate_arm" "$candidate_arm,$baseline_arm" \
        --waves 8 --warmup 2 --cuda-graph required
    cp "$output/qa-runs/data.json" "$output/qa.json"
    python -u "$validation/run_poisson.py" "$inputs" "$output" \
        --load stress12 --seed 20261129 --compare-c4 syncfree
) 9>"$experiment_root/validation/gpu.lock"
python "$validation/summarize_scaling.py" ablation "$output/qa.json" "$output/qa-summary.json" \
    --arms "$baseline_arm" "$candidate_arm"
python "$validation/analyze_poisson.py" "$output/poisson-stress12.json" \
    --attach-logs --output "$output/poisson-summary.json"
python "$validation/prefill-sync/audit_launches.py" "$output"
