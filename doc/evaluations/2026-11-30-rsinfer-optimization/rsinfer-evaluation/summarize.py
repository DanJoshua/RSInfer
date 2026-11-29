"""Summarize repeated CPU replay runs without pooling high-variance latency samples."""

from __future__ import annotations

import argparse
import json
import re
import statistics
from pathlib import Path

RUN_NAME = re.compile(r"(kv-pressure|state-pressure|roomy)-(scan|index|bulk|both)-(\d+)")
METRICS = ("_plan_step", "admit", "reserve", "commit", "evict_pages", "evict_states")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    options = parser.parse_args()
    groups = {}
    for path in sorted(options.directory.glob("*.json")):
        if match := RUN_NAME.fullmatch(path.stem):
            scenario, variant, repeat = match.groups()
            groups.setdefault(scenario, {}).setdefault(variant, {})[int(repeat)] = json.loads(path.read_text())

    summary = {}
    workload = set()
    output_hashes = set()
    for scenario, variants in groups.items():
        scenario_summary = summary[scenario] = {}
        assert set(variants) == {"scan", "index", "bulk", "both"}
        repeat_sets = {frozenset(runs) for runs in variants.values()}
        assert len(repeat_sets) == 1
        observed_settings = set()
        for variant, runs in variants.items():
            cases = list(runs.values())
            group_summary = scenario_summary[variant] = {"repeats": len(cases)}
            for case in cases:
                workload.add((tuple(case["session_ids"]), case["requests"], case["input_tokens"]))
                output_hashes.add(case["output_sha256"])
                observed_settings.add(tuple(sorted(case["settings"].items())))
            for metric in ("prefix_hit_requests", "cached_tokens", "page_eviction_requests", "state_eviction_requests"):
                group_summary[metric] = [case[metric] for case in cases]
            for name in METRICS:
                timed = [case["timings"].get(name) for case in cases]
                cost = {"run_total_ms": [timing["sum_ms"] if timing else 0 for timing in timed]}
                cost["sum_ms"] = statistics.median(cost["run_total_ms"])
                for percentile in ("p50_us", "p95_us", "p99_us"):
                    values = [timing[percentile] for timing in timed if timing]
                    cost[percentile] = statistics.median(values) if values else None
                group_summary[name] = cost
        assert len(observed_settings) == 1

    assert len(workload) == len(output_hashes) == 1
    _, requests, input_tokens = workload.pop()
    print(json.dumps({"requests": requests, "input_tokens": input_tokens,
                      "output_sha256": output_hashes.pop(), "scenarios": summary}, indent=2))


if __name__ == "__main__":
    main()
