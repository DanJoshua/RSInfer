#!/usr/bin/env bash
set -euo pipefail
root=${1:?Usage: bash run_cadence_resources.sh EXPERIMENT_ROOT PRIOR_DRIVER_PID}
prior_pid=${2:?The verified previous driver PID is required}
cd -- "$root"
prior="$root/validation/cadence-confirmation-20261130"
out="$root/validation/cadence-resources160-20261130"
mkdir -p "$out"
trap 'job_exit=$?; printf "%s\n" "$job_exit" > "$out/exit-code.txt"' EXIT
echo "Waiting for confirmation driver $prior_pid"
while [[ ! -f "$prior/exit-code.txt" ]] && kill -0 "$prior_pid" 2>/dev/null; do
    sleep 5
done
[[ -f "$prior/exit-code.txt" ]] || { echo 'Prior driver ended without a completion marker'; exit 1; }
[[ $(cat "$prior/exit-code.txt") == 0 ]] || { echo 'Prior confirmation failed'; exit 1; }
. ./env.sh
cp validation/run_capacity.py "$out/harness.py"
cp validation/analyze_capacity.py "$out/analyzer.py"
python validation/run_capacity.py "$root" "$out" \
    --rates 16 --arms C4 O1 D1 --rounds 2 --duration 90 --window 15 75 \
    --seed 20261130 --gdn-slots 160
python validation/analyze_capacity.py "$out/capacity-16.json" \
    --output "$out/summary.json" --resamples 2000
