#!/usr/bin/env bash
# Modified 2026-11-30 by DanJoshua: locate the fork checkout for archived replay scripts.
set -euo pipefail

here=$(cd -- "$(dirname -- "$0")" && pwd)
repo=$(git -C "$here" rev-parse --show-toplevel)
trace=$(realpath -- "${1:?Usage: bash run.sh TRACE_JSONL OUTPUT_DIR [REPEATS]}")
out=$(realpath -m -- "${2:?Usage: bash run.sh TRACE_JSONL OUTPUT_DIR [REPEATS]}")
repeats=${3:-3}
python_bin=${RSINFER_PYTHON:-python3}
baseline=c7a1947ec1505d41db4ead4bdea0eaaf5e03757a

mkdir -p "$out"
variants=$(mktemp -d)
trap 'rm -rf -- "$variants"' EXIT
git -C "$repo" archive "$baseline" | tar -x -C "$variants"
mv "$variants/engine" "$variants/source-engine"
mv "$variants/tests" "$variants/source-tests"

for name in scan index bulk both; do
    checkout="$variants/$name"
    mkdir -p "$checkout"
    cp -a "$variants/source-engine" "$checkout/engine"
    cp -a "$variants/source-tests" "$checkout/tests"
    if [[ "$name" == index || "$name" == both ]]; then
        git -C "$checkout" apply "$here/radix-index.patch"
    fi
    if [[ "$name" == bulk || "$name" == both ]]; then
        git -C "$checkout" apply "$here/bulk-allocation.patch"
    fi
done

run_replay() {
    local name=$1
    shift
    local checkout="$variants/$name"
    local -a command=("$python_bin")
    if [[ -n "${RSINFER_CPU:-}" ]]; then
        command=(taskset -c "$RSINFER_CPU" "${command[@]}")
    fi
    PYTHONPATH="$checkout/engine:$checkout${PYTHONPATH:+:$PYTHONPATH}" "${command[@]}" "$here/replay.py" "$trace" "$@"
}

for ((repeat = 1; repeat <= repeats; repeat++)); do
    order=(scan index bulk both)
    if (( repeat % 2 == 0 )); then
        order=(both bulk index scan)
    fi
    for scenario in kv-pressure state-pressure roomy; do
        case "$scenario" in
            kv-pressure) pages=6500; slots=64 ;;
            state-pressure) pages=250000; slots=64 ;;
            roomy) pages=250000; slots=4096 ;;
        esac
        for name in "${order[@]}"; do
            echo "run $repeat $scenario $name"
            stem="$out/$scenario-$name-$repeat"
            run_replay "$name" "$stem.json" --pages "$pages" --slots "$slots" > "$stem.log" 2>&1
        done
    done
done

run_replay index "$out/profile-before.json" --pages 6500 --slots 64 --profile "$out/before.prof" > "$out/profile-before.log" 2>&1
run_replay both "$out/profile-after.json" --pages 6500 --slots 64 --profile "$out/after.prof" > "$out/profile-after.log" 2>&1
