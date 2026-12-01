"""Summarize module 3A scaling or module 3B paired mixed-QA ablation from raw SSE events."""
import argparse
from collections import Counter
from functools import lru_cache
import json
from pathlib import Path

import numpy as np

C1 = "4096mixed@after-mixed"
C2 = "4096mixed@after-dirb"
SCALING = ["B0", "B0+DirB", "C4"]


def groups(runs, variants):
    expected = [(round_id, variant) for round_id, order in enumerate((variants, variants[::-1]))
                for variant in order]
    if [(r["round"], r["variant"]) for r in runs] != expected:
        raise ValueError(f"incomplete or unordered reverse-order runs; expected {expected}")
    return {v: [r for r in runs if r["variant"] == v] for v in variants}


def verify_rows(wave):
    for row in wave:
        ts = row["token_times"]
        if not (len(ts) == row["output_tokens"] and ts and row["start"] <= ts[0]
                and ts[-1] <= row["end"] and ts[0] == row["first"]
                and all(y >= x for x, y in zip(ts, ts[1:]))
                and row["correct"] == (row["answer"] == row["pred"])):
            raise ValueError(f"invalid timestamps, SSE count, or correctness in {row['id']}")


def pair_counts(a, b):
    counts = Counter()
    for wa, wb in zip(a, b, strict=True):
        for left, right in zip(wa, wb, strict=True):
            keys = ("id", "kind", "prompt_sha256", "answer", "input_tokens", "output_tokens")
            if any(left.get(k) != right.get(k) for k in keys):
                raise ValueError(f"unpaired inputs {left['id']} and {right['id']}")
            counts["paired"] += 1
            counts["different_text_hash"] += left["text_sha256"] != right["text_sha256"]
            counts["lost_correct"] += left["correct"] and not right["correct"]
            counts["gained_correct"] += right["correct"] and not left["correct"]
    return dict(counts)


def wave_values(rows, mixed):
    verify_rows(rows)
    gap_rows = [r for r in rows if not mixed or r["kind"] == "short"]
    first_rows = [r for r in rows if not mixed or r["kind"] == "long"]
    gaps = [1000. * np.diff(r["token_times"]) for r in gap_rows]
    values = {
        "gap": np.concatenate(gaps),
        "max": np.array([g.max() for g in gaps]),
        "ttft": np.array([1000. * (r["first"] - r["start"]) for r in first_rows]),
        "span": max(r["end"] for r in rows) - min(r["start"] for r in rows),
        "tokens": sum(r["output_tokens"] for r in rows),
    }
    if not mixed:
        # From the latest first token to the earliest last token every request is
        # decoding. Exclude the left endpoint so N timestamps span N-1 intervals.
        start, end = max(r["first"] for r in rows), min(r["token_times"][-1] for r in rows)
        if end > start:
            values["common_span"] = end - start
            values["common_tokens"] = sum(start < t <= end for r in rows for t in r["token_times"])
    return values


def metrics(waves):
    gaps = np.concatenate([w["gap"] for w in waves])
    ttft = np.concatenate([w["ttft"] for w in waves])
    maxima = np.concatenate([w["max"] for w in waves])
    gap50, gap95 = np.percentile(gaps, [50, 95]).tolist()
    first50, first95 = np.percentile(ttft, [50, 95]).tolist()
    scores = {
        "gap_p50_ms": gap50, "gap_p95_ms": gap95, "request_max_gap_p95_ms": float(np.percentile(maxima, 95)),
        "ttft_p50_ms": first50, "ttft_p95_ms": first95,
        "output_tok_s": sum(w["tokens"] for w in waves) / sum(w["span"] for w in waves),
    }
    if all("common_span" in w for w in waves):
        scores["common_decode_tok_s"] = sum(w["common_tokens"] for w in waves) / sum(w["common_span"] for w in waves)
    return scores


def counts(waves):
    out = {}
    for wave in waves:
        for row in wave:
            group = out.setdefault(row.get("kind", "decode"), {"correct": 0, "requests": 0})
            group["requests"] += 1
            group["correct"] += int(row["correct"])
    return out


def paired_intervals(a_rounds, b_rounds, resamples):
    n = len(a_rounds[0])
    if n < 2 or any(len(run) != n for run in [*a_rounds, *b_rounds]):
        raise ValueError("paired intervals need two or more matched wave seeds per round")

    # The order of sampled seeds cannot affect a pooled quantile or sum. Caching
    # repeated multisets makes the high-concurrency bootstrap inexpensive.
    @lru_cache(maxsize=256)
    def difference(indices):
        a, b = (metrics([run[i] for run in rounds for i in indices]) for rounds in (a_rounds, b_rounds))
        return {k: b[k] - a[k] for k in a}

    delta = difference(tuple(range(n)))
    samples = {k: [] for k in delta}
    rng = np.random.default_rng(20261129)
    for _ in range(resamples):
        sample = difference(tuple(sorted(rng.integers(n, size=n))))
        for k in samples:
            samples[k].append(sample[k])
    return delta, {k: np.percentile(s, [2.5, 97.5]).tolist() for k, s in samples.items()}


def ablation(runs, resamples, baseline=C1, candidate=C2):
    by = groups(runs, [baseline, candidate])
    raw = {v: [r["waves"] for r in by[v]] for v in by}
    n = len(raw[baseline][0])
    if n < 2 or any(len(w) != n for variant in raw.values() for w in variant):
        raise ValueError("expected the same wave seeds in both rounds of every variant")
    pairing = [pair_counts(a, b) for a, b in zip(raw[baseline], raw[candidate], strict=True)]
    repeat = {v: pair_counts(*raw[v]) for v in by}
    scores = {v: [[wave_values(wave, True) for wave in run] for run in raw[v]] for v in by}
    per_round = {v: [metrics(run) for run in score] for v, score in scores.items()}

    observed = {v: metrics(score[0] + score[1]) for v, score in scores.items()}
    delta, intervals = paired_intervals(scores[baseline], scores[candidate], resamples)
    return {"baseline": baseline, "candidate": candidate, "paired_wave_seeds": n, "rounds": 2, "bootstrap_resamples": resamples, "seed": 20261129,
            "metric_scope": "SSE gaps and maxima for ARC; TTFT for retrieval; output/s across each full wave",
            "bootstrap_unit": "wave seed with both matched AB/BA rounds retained together",
            "per_round": per_round, "pooled": observed, "C2_minus_C1": delta,
            "paired_percentile_95pct": intervals,
            "quality": {v: counts(raw[v][0] + raw[v][1]) for v in by},
            "C1_to_C2_paired_outputs_by_round": pairing, "same_variant_cross_round": repeat}


def scaling(runs, resamples):
    by = groups(runs, SCALING)
    points = {}
    levels = sorted(int(level) for level in runs[0]["waves"])
    if any(sorted(map(int, r["waves"])) != levels for r in runs):
        raise ValueError("missing level in the scaling curve")
    for c in levels:
        raw = {v: [r["waves"][str(c)] for r in by[v]] for v in by}
        if not all(len(wave) == c and all(row["input_tokens"] == row["output_tokens"] == 128 for row in wave)
                   for rounds in raw.values() for run in rounds for wave in run):
            raise ValueError(f"expected {c} simultaneous 128-in/128-out requests per wave")
        point = {}
        scores = {v: [[wave_values(wave, False) for wave in run] for run in raw[v]] for v in by}
        # Only compare full-concurrency decoding rates if all variants reached the
        # requested number of streams in every wave at this load level.
        if not all("common_span" in w for rounds in scores.values() for run in rounds for w in run):
            for rounds in scores.values():
                for run in rounds:
                    for w in run:
                        w.pop("common_span", None)
                        w.pop("common_tokens", None)
        for v in by:
            waves = raw[v][0] + raw[v][1]
            data = scores[v]
            # Each request is already emitting if its first and last events bracket this interval.
            common_ms = [1000. * (min(r["token_times"][-1] for r in w) - max(r["first"] for r in w))
                         for w in waves]
            peaks = []
            for wave in waves:
                active = peak = 0
                for _, change in sorted(event for r in wave for event in ((r["first"], 1), (r["token_times"][-1], -1))):
                    active += change
                    peak = max(peak, active)
                peaks.append(peak)
            point[v] = {"per_round": [metrics(run) for run in data], "pooled": metrics(data[0] + data[1]),
                        "quality": counts(waves), "cross_round": pair_counts(*raw[v]),
                        "min_common_streaming_ms": max(0., min(common_ms)), "wave_peak_streams": peaks,
                        "max_launch_spread_ms": max(1000. * (max(r["start"] for r in w) -
                                                              min(r["start"] for r in w)) for w in waves)}
            if v != "B0":
                point[v]["paired_from_B0"] = [pair_counts(a, b) for a, b in zip(raw["B0"], raw[v], strict=True)]
                delta, intervals = paired_intervals(scores["B0"], data, resamples)
                point[v].update(minus_B0=delta, paired_percentile_95pct=intervals)
        points[str(c)] = point
    return {"metric_scope": "client-observed SSE; output/s includes submission, prefill and drain",
            "bootstrap_resamples": resamples, "seed": 20261129,
            "bootstrap_unit": "wave seed with both matched AB/BA rounds retained together", "points": points}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["scaling", "ablation"])
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--arms", nargs=2, default=(C1, C2), metavar=("BASE", "CANDIDATE"),
                        help="variant labels in the first ablation round")
    parser.add_argument("--resamples", type=int, default=2000)
    args = parser.parse_args()
    if args.resamples < 1:
        parser.error("--resamples must be positive")
    runs = json.loads(args.input.read_text())
    report = scaling(runs, args.resamples) if args.mode == "scaling" else ablation(runs, args.resamples, *args.arms)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
