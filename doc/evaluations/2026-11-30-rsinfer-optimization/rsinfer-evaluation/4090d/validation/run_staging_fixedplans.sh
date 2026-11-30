#!/usr/bin/env bash
set -euo pipefail
root=${1:?Usage: bash run_staging_fixedplans.sh EXPERIMENT_ROOT PRIOR_DRIVER_PID}
prior_pid=${2:?The verified resources driver PID is required}
cd -- "$root"
prior="$root/validation/cadence-resources160-20261130"
out="$root/validation/staging-fixedplan-20261130"
mkdir -p "$out"
trap 'job_exit=$?; printf "%s\n" "$job_exit" > "$out/exit-code.txt"' EXIT
echo "Waiting for resources driver $prior_pid"
while [[ ! -f "$prior/exit-code.txt" ]] && kill -0 "$prior_pid" 2>/dev/null; do
    sleep 5
done
[[ -f "$prior/exit-code.txt" && $(cat "$prior/exit-code.txt") == 0 ]] || exit 1
. ./env.sh
cp validation/probe_staging_fixedplans.py "$out/probe.py"
for label in baseline-a baseline-b staged; do
    source=after-mixed
    [[ "$label" != staged ]] || source=after-dirb
    PYTHONPATH="$root/$source/engine:$root/$source:$root" python validation/probe_staging_fixedplans.py \
        run "$root" "$root/$source" "$out/$label.json" > "$out/$label.log" 2>&1
done
python validation/probe_staging_fixedplans.py compare \
    "$out/baseline-a.json" "$out/baseline-b.json" "$out/staged.json" --output "$out/summary.json"
