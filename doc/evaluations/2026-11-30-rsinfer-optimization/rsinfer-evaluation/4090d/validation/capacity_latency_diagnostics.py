"""Post-plan descriptive checks for first-token waits and end-to-end latency.

These diagnostics supplement the predeclared outcomes; request-level percentiles
are descriptive and do not supply independent-sample confidence intervals.
"""
import argparse
import json
from pathlib import Path

import numpy as np


def summarize(raw):
    pooled, per_run = {}, []
    lo, hi = raw["window_s"]
    for run in raw["runs"]:
        values = {f"{kind}_{metric}_ms": [] for kind in ("short", "long")
                  for metric in ("ttft", "e2e")}
        errors = 0
        for case, row in zip(raw["trace"], run["requests"], strict=True):
            if case["index"] != row["index"]:
                raise ValueError("request index does not match trace")
            if not lo <= case["offset_s"] < hi:
                continue
            if "error" in row:
                errors += 1
                continue
            start, first, end = row["start_s"], row["token_times_s"][0], row["end_s"]
            if not start <= first <= end:
                raise ValueError("invalid event timestamps")
            values[f"{case['kind']}_ttft_ms"].append(1000 * (first - start))
            values[f"{case['kind']}_e2e_ms"].append(1000 * (end - start))
        group = pooled.setdefault(run["variant"], {key: [] for key in values})
        for key, samples in values.items():
            group[key].extend(samples)
        per_run.append(dict(variant=run["variant"], round=run["round"], errors=errors,
                            metrics=percentiles(values)))
    return dict(scope="Post-plan descriptive latency diagnostics; no inferential significance claim.",
                per_run=per_run, pooled={arm: percentiles(values) for arm, values in pooled.items()})


def percentiles(values):
    return {name: dict(n=len(samples), **{f"p{q}": float(np.percentile(samples, q))
                                        for q in (50, 95, 99)})
            for name, samples in values.items() if samples}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = summarize(json.loads(args.raw.read_text()))
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result["pooled"], indent=2))


if __name__ == "__main__":
    main()
