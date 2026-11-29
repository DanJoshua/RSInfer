"""Summarize the standalone and combined changes against the same CPU replay baseline."""

import argparse
import json
from pathlib import Path
from statistics import median

CONDITIONS = ("pressure", "roomy")
VARIANTS = ("base", "bulk", "prefill", "routing", "all")


def summarize(directory):
    summary = {}
    for condition in CONDITIONS:
        groups = {}
        signatures = set()
        for variant in VARIANTS:
            files = [directory / f"{condition}-{variant}-{repeat}.json" for repeat in range(3)]
            runs = [json.loads(file.read_text()) for file in files]
            for run in runs:
                signatures.add((run["requests"], run["plan_record_sha256"], run["output_sha256"]))
            groups[variant] = {
                metric: [run["timings"][metric][stat] for run in runs]
                for metric, stat in (("_plan_step", "sum_ms"), ("admit", "p99_us"),
                                     ("_view", "sum_ms"), ("_carry_out", "sum_ms"))
            }
        assert len(signatures) == 1, (condition, signatures)
        median_metrics = {
            name: {metric: median(values) for metric, values in metrics.items()}
            for name, metrics in groups.items()
        }
        for name, metrics in median_metrics.items():
            metrics["planning_change_pct"] = 100 * (metrics["_plan_step"] /
                                                      median_metrics["base"]["_plan_step"] - 1)
        summary[condition] = {"requests": next(iter(signatures))[0], "medians": median_metrics,
                              "individual_runs": groups}
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    print(json.dumps(summarize(args.directory), indent=2))
