#!/usr/bin/env bash
set -euo pipefail
root=${1:?Usage: bash run_cadence_confirmation.sh EXPERIMENT_ROOT}
cd -- "$root"
. ./env.sh
job_dir="$root/validation/cadence-confirmation-20261130"
mkdir -p "$job_dir"
trap 'job_exit=$?; printf "%s\n" "$job_exit" > "$job_dir/exit-code.txt"' EXIT
cp validation/run_capacity.py "$job_dir/harness.py"
cp validation/analyze_capacity.py "$job_dir/analyzer.py"
python validation/run_capacity.py "$root" "$job_dir/stress16" \
    --rates 16 --arms C4 O1 D1 --rounds 2 --duration 90 --window 15 75 --seed 20261130
python validation/analyze_capacity.py "$job_dir/stress16/capacity-16.json" \
    --output "$job_dir/stress16/summary.json" --resamples 2000
python validation/run_capacity.py "$root" "$job_dir/ablation12" \
    --rates 12 --arms B1 A B C4 D1 --rounds 2 --duration 90 --window 15 75 --seed 20261130
python validation/analyze_capacity.py "$job_dir/ablation12/capacity-12.json" \
    --output "$job_dir/ablation12/summary.json" --resamples 2000
