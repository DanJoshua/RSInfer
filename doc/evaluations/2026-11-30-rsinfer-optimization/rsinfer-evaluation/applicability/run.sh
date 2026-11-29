#!/usr/bin/env bash
# Modified 2026-11-30 by DanJoshua: locate the fork checkout for archived replay scripts.
set -euo pipefail
here=$(cd -- "$(dirname -- "$0")" && pwd)
repo=$(git -C "$here" rev-parse --show-toplevel)
trace=$(realpath -- "${1:?pass the Weka JSONL path}")
output=$(realpath -m -- "${2:?pass an output directory}")
python_bin=${RSINFER_PYTHON:-python3}
mkdir -p "$output"
checkouts=$(mktemp -d)
trap 'rm -rf -- "$checkouts"' EXIT
mkdir "$checkouts/base"
git -C "$repo" archive c7a1947ec1505d41db4ead4bdea0eaaf5e03757a | tar -x -C "$checkouts/base"
for variant in bulk prefill routing all; do
    cp -a "$checkouts/base" "$checkouts/$variant"
done
for variant in bulk all; do
    git -C "$checkouts/$variant" apply "$here/../bulk-allocation.patch"
done
for variant in prefill all; do
    git -C "$checkouts/$variant" apply "$here/../prefill/scheduler.patch"
done
for variant in routing all; do
    git -C "$checkouts/$variant" apply "$here/../routing/scheduler.patch"
done
runner=("$python_bin")
if [[ -n "${RSINFER_CPU:-}" ]]; then
    runner=(taskset -c "$RSINFER_CPU" "$python_bin")
fi
orders=("base bulk prefill routing all" "all routing prefill bulk base" "prefill all base routing bulk")
for i in "${!orders[@]}"; do
    for condition in pressure roomy; do
        case "$condition" in
            pressure) pages=6500; slots=64 ;;
            roomy) pages=250000; slots=4096 ;;
        esac
        for variant in ${orders[i]}; do
            checkout="$checkouts/$variant"
            stem="$output/$condition-$variant-$i"
            PYTHONPATH="$checkout/engine:$checkout${PYTHONPATH:+:$PYTHONPATH}" "${runner[@]}" "$here/../replay.py" "$trace" "$stem.json" --pages "$pages" --slots "$slots" > "$stem.log" 2>&1
        done
    done
done
