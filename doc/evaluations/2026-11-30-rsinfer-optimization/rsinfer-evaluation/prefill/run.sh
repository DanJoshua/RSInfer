#!/usr/bin/env bash
# Modified 2026-11-30 by DanJoshua: locate the fork checkout for archived replay scripts.
set -euo pipefail

here=$(cd -- "$(dirname -- "$0")" && pwd)
repo=$(git -C "$here" rev-parse --show-toplevel)
trace=$(realpath -- "${1:?Usage: bash run.sh TRACE_JSONL OUTPUT_DIR [REPEATS]}")
out=$(realpath -m -- "${2:?Usage: bash run.sh TRACE_JSONL OUTPUT_DIR [REPEATS]}")
repeats=${3:-3}
experiment=${4:-prefill}
command=("${RSINFER_PYTHON:-python3}")
if [[ -n "${RSINFER_CPU:-}" ]]; then
    command=(taskset -c "$RSINFER_CPU" "${command[@]}")
fi

mkdir -p "$out"
checkouts=$(mktemp -d)
trap 'rm -rf -- "$checkouts"' EXIT
mkdir "$checkouts/before"
git -C "$repo" archive c7a1947ec1505d41db4ead4bdea0eaaf5e03757a | tar -x -C "$checkouts/before"
git -C "$checkouts/before" apply "$here/../bulk-allocation.patch"
if [[ "$experiment" == routing ]]; then
    git -C "$checkouts/before" apply "$here/scheduler.patch"
fi
cp -a "$checkouts/before" "$checkouts/after"
case "$experiment" in
    prefill) git -C "$checkouts/after" apply "$here/scheduler.patch" ;;
    routing) git -C "$checkouts/after" apply "$here/../routing/scheduler.patch" ;;
    *) echo "Unknown experiment: $experiment" >&2; exit 2 ;;
esac

for ((repeat=1; repeat<=repeats; repeat++)); do
    order=(before after)
    if ((repeat % 2 == 0)); then
        order=(after before)
    fi
    for variant in "${order[@]}"; do
        checkout="$checkouts/$variant"
        for scenario in kv-pressure roomy; do
            case "$scenario" in
                kv-pressure) pages=6500; slots=64 ;;
                roomy) pages=250000; slots=4096 ;;
            esac
            stem="$out/$scenario-$variant-$repeat"
            PYTHONPATH="$checkout/engine:$checkout${PYTHONPATH:+:$PYTHONPATH}" \
                "${command[@]}" "$here/../replay.py" "$trace" "$stem.json" \
                --pages "$pages" --slots "$slots" > "$stem.log" 2>&1
        done
    done
done
