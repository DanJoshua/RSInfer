"""Summarize window event rates and full outcomes of window arrivals in paired 10 s blocks."""
import argparse
import hashlib
import json
from pathlib import Path
import re

import numpy as np

BLOCK_S = 10
QUANTILES = (50, 95, 99)
BOOT_SEED = 1947


def collect(raw, run):
    trace, requests = raw["trace"], run["requests"]
    lo, hi = raw["window_s"]
    width = hi - lo
    if width % BLOCK_S:
        raise ValueError(f"window width {width} must be divisible by {BLOCK_S}")
    blocks = [dict(tokens=0, done=0, gaps=[], maxima=[], ttft=[], short=[], long=[],
                   short_visible=[], long_visible=[], short_unanswered=0, long_unanswered=0)
              for _ in range(int(width / BLOCK_S))]
    cohort = {"short": {}, "long": {}}
    timestamps, input_sizes, lags = [], {"short": [], "long": []}, []
    counts, in_flight = [], []
    for case, row in zip(trace, requests, strict=True):
        if case["index"] != row["index"]:
            raise ValueError("request indices differ from the trace")
        sent, end, due = row["start_s"], row["end_s"], case["offset_s"]
        lags.append(1000 * (sent - due))
        in_flight.append((sent, end))
        if "error" in row:
            # Retain partial event deliveries in the window rate even on a bad run.
            timestamps.extend(row["token_times_s"])
            continue
        times = np.array(row["token_times_s"])
        if (row["output_tokens"] != len(times) or len(times) != case["max_tokens"]
                or not sent <= times[0] <= times[-1] <= end or np.any(np.diff(times) < 0)
                or row["correct"] != (row["pred"] == case["answer"])):
            raise ValueError(f"bad or incomplete sample for {case['id']}")
        timestamps.extend(times)
        counts.append(end)
        if not lo <= due < hi:
            continue
        kind = case["kind"]
        block = blocks[int((due - lo) // BLOCK_S)]
        block[kind].append(int(row["correct"]))
        visible = re.sub(r"<think>.*?(?:</think>|$)", "", row["text"], flags=re.DOTALL).strip()
        choice = re.match(r"(?:[Aa]nswer\s*:\s*)?[*_(\s]*([A-D])\b", visible)
        block[f"{kind}_visible"].append(int(choice is not None and choice[1] == case["answer"]))
        block[f"{kind}_unanswered"] += choice is None
        cohort[kind][case["index"]] = (row["correct"], row["pred"])
        input_sizes[kind].append(row["input_tokens"])
        if kind == "short":
            gaps = 1000 * np.diff(times)
            block["gaps"].extend(gaps)
            block["maxima"].append(max(gaps))
        else:
            block["ttft"].append(1000 * (times[0] - sent))

    cuts = np.arange(lo, hi + 1, BLOCK_S)
    for key, values in (("tokens", timestamps), ("done", counts)):
        times = np.asarray(values)
        hist, _ = np.histogram(times[(times >= lo) & (times < hi)], bins=cuts)
        for block, value in zip(blocks, hist, strict=True):
            block[key] = int(value)

    edges = sorted((t, delta) for start, end in in_flight if start < hi and end > lo
                   for t, delta in ((max(start, lo), 1), (min(end, hi), -1)))
    active = peak = 0
    previous, busy = lo, 0.0
    for t, delta in edges:
        if active:
            busy += t - previous
        active += delta
        peak = max(peak, active)
        previous = t
    offered = [c for c in trace if lo <= c["offset_s"] < hi]
    diag = dict(all_requests=len(trace), errors=sum("error" in r for r in requests),
                steady_offered_req_s=len(offered) / width,
                steady_offered_output_tok_s=sum(c["max_tokens"] for c in offered) / width,
                in_flight_peak=peak, window_with_in_flight_pct=100 * busy / width,
                http_non_200=sum(r.get("http_status") != 200 for r in requests),
                timeouts=sum("Timeout" in r.get("error", "") for r in requests),
                health_status=run["health_status"],
                arrival_lag_p95_ms=float(np.percentile(lags, 95)), arrival_lag_max_ms=max(lags),
                outstanding_mean=sum(max(0, min(end, hi) - max(start, lo)) for start, end in in_flight) / width,
                outstanding_at_window_boundaries=[int(sum(start <= t < end for start, end in in_flight)) for t in cuts],
                drain_after_submission_window_s=max(0, max(end for _, end in in_flight) - raw["duration_s"]),
                input_token_bounds={k: [min(v), max(v)] if v else None for k, v in input_sizes.items()},
                steady_long_over_4096=sum(n > 4096 for n in input_sizes["long"]))
    if "graph" in run:
        diag["graph"] = run["graph"]
        diag["role_tracebacks"] = run["role_tracebacks"]
    return blocks, diag, cohort


def metrics(blocks):
    elapsed = len(blocks) * BLOCK_S
    data = {"output_tok_s": sum(b["tokens"] for b in blocks) / elapsed,
            "completed_req_s": sum(b["done"] for b in blocks) / elapsed}
    arrays = {key: np.concatenate([np.asarray(b[key]) for b in blocks])
              for key in ("gaps", "maxima", "ttft", "short", "long", "short_visible", "long_visible")}
    for key, name in (("gaps", "short_tpot"), ("maxima", "short_max_gap"), ("ttft", "long_ttft")):
        values = arrays[key]
        for q, value in zip(QUANTILES, np.percentile(values, QUANTILES) if len(values)
                            else [None] * len(QUANTILES), strict=True):
            data[f"{name}_p{q}_ms"] = None if value is None else float(value)
    maxima = arrays["maxima"]
    for threshold in (150, 200):
        data[f"short_over_{threshold}ms_pct"] = float(100 * np.mean(maxima > threshold)) if len(maxima) else None
    for kind in ("short", "long", "short_visible", "long_visible"):
        data[f"{kind}_accuracy_pct"] = float(100 * np.mean(arrays[kind])) if len(arrays[kind]) else None
    return data


def counts(blocks):
    maxima = [v for b in blocks for v in b["maxima"]]
    return {**{f"{kind}_no_visible_choice": sum(b[f"{kind}_unanswered"] for b in blocks) for kind in ("short", "long")},
            "short_over_150ms": sum(v > 150 for v in map(float, maxima)),
            "short_over_200ms": sum(v > 200 for v in map(float, maxima)),
            **{f"{kind}_correct_of": [sum(sum(b[kind]) for b in blocks), sum(len(b[kind]) for b in blocks)]
               for kind in ("short", "long", "short_visible", "long_visible")}}


def compare(a, b, resamples):
    # Blocks with the same offsets in *both rounds* form one cluster, shared across arms.
    # Resampling them together does not treat repeated arrival tables as independent traces.
    rounds = sorted(a)
    n = len(a[rounds[0]][0])
    cluster = lambda runs, indices: [runs[r][0][i] for r in rounds for i in indices]
    full = (metrics(cluster(a, range(n))), metrics(cluster(b, range(n))))
    delta = {k: v - full[0][k] for k, v in full[1].items() if v is not None and full[0][k] is not None}
    rng = np.random.default_rng(BOOT_SEED)
    differences = {k: [] for k in delta}
    # Bootstrap draws often have identical block multiplicities. Cache those summaries.
    cache = {}
    for _ in range(resamples):
        indices = tuple(sorted(rng.integers(0, n, size=n).tolist()))
        if indices not in cache:
            x, y = metrics(cluster(a, indices)), metrics(cluster(b, indices))
            cache[indices] = {k: y[k] - x[k] for k in delta if x[k] is not None and y[k] is not None}
        for k, value in cache[indices].items():
            differences[k].append(value)
    paired_answers = {}
    for kind in ("short", "long"):
        pairs = []
        for r in rounds:
            x, y = a[r][2][kind], b[r][2][kind]
            if x.keys() != y.keys():
                raise ValueError(f"unpaired {kind} answers")
            pairs.extend((x[k], y[k]) for k in x)
        paired_answers[kind] = {
            "pairs": len(pairs), "different_predictions": sum(x[1] != y[1] for x, y in pairs),
            "lost_correct": sum(x[0] and not y[0] for x, y in pairs),
            "gained_correct": sum(y[0] and not x[0] for x, y in pairs),
        }
    return dict(delta=delta, bootstrap_95pct={k: np.percentile(v, (2.5, 97.5)).tolist()
                                              for k, v in differences.items() if v},
                paired_answers=paired_answers)


def summarize(raw, resamples):
    if hashlib.sha256(json.dumps(raw["trace"], sort_keys=True).encode()).hexdigest() != raw["trace_sha256"]:
        raise ValueError("arrival trace hash mismatch")
    results, per_run = {}, []
    for run in raw["runs"]:
        key, iteration = run["variant"], run["round"]
        group = results.setdefault(key, {})
        if iteration in group:
            raise ValueError(f"duplicate {key} round {iteration}")
        blocks, diag, cohort = group[iteration] = collect(raw, run)
        per_run.append(dict(round=iteration, variant=key, diagnostics=diag, counts=counts(blocks),
                            **metrics(blocks)))
    pooled = {}
    for key, values in results.items():
        blocks = [block for rows, _, _ in values.values() for block in rows]
        pooled[key] = {**metrics(blocks), "counts": counts(blocks)}
    comparisons = {}
    for control, candidate in (("B0", "C4"), ("B1", "C4"), ("C4", "SyncFree")):
        pair = [results.get(arm, {}) for arm in (control, candidate)]
        if all(r.keys() == {0, 1} and all(not d["errors"] and d["health_status"] == 200 for _, d, _ in r.values())
               for r in pair):
            comparisons[f"{candidate} minus {control}"] = compare(*pair, resamples)
    return dict(trace_sha256=raw["trace_sha256"], window_s=raw["window_s"], block_s=BLOCK_S,
                paired_block_resamples=resamples, seed=BOOT_SEED,
                per_run=per_run, pooled=pooled, comparisons=comparisons)


def attach_logs(raw, path):
    from run_scaling import graph_info

    for run in raw["runs"]:
        directory = Path(run["run_dir"])
        logs = {f.parent.name.rsplit("-", 2)[0]: f.read_text(errors="replace")
                for f in directory.glob("*/snapshots/.run/*/log")}
        if logs.keys() != {"frontend", "sched", "worker"}:
            raise ValueError(f"incomplete role logs from {directory}: {logs.keys()}")
        run["graph"] = graph_info(directory)
        run["role_logs"] = logs
        run["role_tracebacks"] = {k: v.count("Traceback (most recent call last):") for k, v in logs.items()}
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(raw, ensure_ascii=False) + "\n")
    tmp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resamples", type=int, default=2000)
    parser.add_argument("--attach-logs", action="store_true", help="embed role logs from retained server run directories")
    args = parser.parse_args()
    if args.resamples < 1:
        parser.error("--resamples must be positive")
    results = {}
    for path in args.raw:
        raw = json.loads(path.read_text())
        if args.attach_logs:
            attach_logs(raw, path)
        if raw["load"] in results:
            raise ValueError(f"duplicate load {raw['load']}")
        results[raw["load"]] = summarize(raw, args.resamples)
    args.output.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
