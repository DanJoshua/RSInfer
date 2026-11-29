"""Summarize mixed-arrival replay reports, pairing whole waves by workload seed."""
import argparse
from itertools import combinations
import json
import math
from pathlib import Path
import random
from statistics import median


def percentile(values, q):
    ordered = sorted(values)
    index = q * (len(ordered) - 1)
    left, right = math.floor(index), math.ceil(index)
    return ordered[left] + (index - left) * (ordered[right] - ordered[left])


def wave_data(wave):
    short = [request for request in wave if request["kind"] == "short"]
    long = [request for request in wave if request["kind"] == "long"]
    first_long = min(request["start"] for request in long)
    gaps = [[1000 * (right - left) for left, right in
             zip(request["token_times"], request["token_times"][1:])] for request in short]
    return {
        "gaps": [gap for request_gaps in gaps for gap in request_gaps],
        "maxima": [max(request_gaps) for request_gaps in gaps],
        "ttft": [1000 * (request["first"] - request["start"]) for request in long],
        "duration": max(request["end"] for request in wave) - min(request["start"] for request in wave),
        "tokens": sum(request["output_tokens"] for request in wave),
        "overlap": sum(request["first"] < first_long < request["token_times"][-1] for request in short),
    }


def metrics(waves):
    return {
        "short_gap_p95_ms": percentile([gap for wave in waves for gap in wave["gaps"]], .95),
        "short_max_gap_median_ms": median(gap for wave in waves for gap in wave["maxima"]),
        "short_max_gap_p95_ms": percentile([gap for wave in waves for gap in wave["maxima"]], .95),
        "long_ttft_p95_ms": percentile([ttft for wave in waves for ttft in wave["ttft"]], .95),
        "output_tok_s": sum(wave["tokens"] for wave in waves) / sum(wave["duration"] for wave in waves),
    }


def hash_disagreements(paired_waves):
    counts_by_kind = {"short": [0, 0], "long": [0, 0]}
    for wa, wb in paired_waves:
        for a, b in zip(wa, wb, strict=True):
            assert (a["kind"], a.get("words", a.get("id")), a["input_tokens"], a["output_tokens"]) == (
                b["kind"], b.get("words", b.get("id")), b["input_tokens"], b["output_tokens"])
            counts = counts_by_kind[a["kind"]]
            counts[0] += a["text_sha256"] != b["text_sha256"]
            counts[1] += 1
    return counts_by_kind


def compare(raw_a, raw_b, resamples):
    assert raw_a.keys() == raw_b.keys()
    scores_a = {key: list(map(wave_data, waves)) for key, waves in raw_a.items()}
    scores_b = {key: list(map(wave_data, waves)) for key, waves in raw_b.items()}
    n = len(next(iter(scores_a.values())))
    assert all(len(waves) == n for waves in list(scores_a.values()) + list(scores_b.values()))

    def scores(data, indices):
        return metrics([waves[i] for waves in data.values() for i in indices])

    def difference(indices):
        base, candidate = scores(scores_a, indices), scores(scores_b, indices)
        return {metric: candidate[metric] - base[metric] for metric in base}

    rng = random.Random(2412)
    observed = difference(range(n))
    samples = [difference(rng.choices(range(n), k=n)) for _ in range(resamples)]
    return {
        "delta": observed,
        "paired_seed_bootstrap_95pct": {
            metric: [percentile([sample[metric] for sample in samples], bound) for bound in (.025, .975)]
            for metric in observed
        },
        "text_hash_disagreements_out_of": hash_disagreements(
            paired for key in raw_a for paired in zip(raw_a[key], raw_b[key], strict=True)
        ),
    }


def summarize(runs, resamples):
    raw = {}
    per_run = []
    for run in runs:
        variant, round_index, waves = run["variant"], run["round"], run["waves"]
        raw.setdefault(variant, {})[round_index] = waves
        data = list(map(wave_data, waves))
        per_run.append({
            "round": round_index,
            "variant": variant,
            "waves": len(waves),
            "short_overlapping_first_long": sum(wave["overlap"] for wave in data),
            "short_requests": sum(len(wave["maxima"]) for wave in data),
            "max_arrival_error_ms": max(
                1000 * abs(request["offset_s"] - expected)
                for wave in waves
                for request, expected in zip(wave, (0, 0, 0, .18, .28, .38, .48), strict=True)
            ),
            **metrics(data),
        })
    return {
        "per_run": per_run,
        "pooled": {
            variant: metrics([wave_data(wave) for waves in rounds.values() for wave in waves])
            for variant, rounds in raw.items()
        },
        "same_variant_cross_round_hash_disagreements_out_of": {
            variant: hash_disagreements(zip(*rounds.values(), strict=True))
            for variant, rounds in raw.items() if len(rounds) == 2
        },
        "comparisons": {
            f"{b} minus {a}": compare(raw[a], raw[b], resamples)
            for a, b in combinations(raw, 2) if raw[a].keys() == raw[b].keys()
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("--resamples", type=int, default=2000)
    args = parser.parse_args()
    print(json.dumps(summarize(json.loads(args.data.read_text()), args.resamples), indent=2))
