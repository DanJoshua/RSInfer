"""Summarize capacity traces, retaining pointwise intervals and all planned arm contrasts."""
import argparse
import json
from pathlib import Path

from analyze_poisson import compare, summarize

CONTRASTS = (("B1", "A"), ("B1", "B"), ("B1", "C4"), ("A", "C4"), ("B", "C4"),
             ("C4", "D1"), ("C4", "D2"), ("C4", "D4"),
             ("O1", "D1"), ("O2", "D2"), ("O4", "D4"))


def analyze(path, resamples, run_root=None):
    from analyze_poisson import collect

    raw = json.loads(path.read_text())
    for run in raw["runs"]:
        if "graph" in run and "role_tracebacks" not in run:
            directory = Path(run["run_dir"])
            if run_root is not None:
                source = Path(run["args"][run["args"].index("--source") + 1])
                directory = run_root / directory.relative_to(source.parent)
            logs = directory.glob("*/snapshots/.run/*/log")
            run["role_tracebacks"] = {p.parent.name.rsplit("-", 2)[0]:
                p.read_text(errors="replace").count("Traceback (most recent call last):") for p in logs}
            if set(run["role_tracebacks"]) != {"frontend", "sched", "worker"}:
                raise ValueError(f"missing process logs: {run['run_dir']}")
    result = summarize(raw, resamples)
    groups = {}
    for run in raw["runs"]:
        groups.setdefault(run["variant"], {})[run["round"]] = collect(raw, run)
    result["comparisons"] = {}
    for control, treatment in CONTRASTS:
        arms = [groups.get(name, {}) for name in (control, treatment)]
        if all(g.keys() == {0, 1} and all(not diag["errors"] and diag["health_status"] == 200
                                        and not any(diag["role_tracebacks"].values())
                                        for _, diag, _ in g.values()) for g in arms):
            result["comparisons"][f"{treatment} minus {control}"] = compare(*arms, resamples)
    result["interval_scope"] = "Pointwise descriptive 95% block-bootstrap intervals; no familywise significance claim."
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resamples", type=int, default=2000)
    parser.add_argument("--run-root", type=Path,
                        help="local archive root for legacy process logs stored under the original experiment root")
    args = parser.parse_args()
    if args.resamples < 1:
        parser.error("positive resamples required")
    result = {path.stem: analyze(path, args.resamples, args.run_root) for path in args.raw}
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    for load, summary in result.items():
        for arm, metrics in summary["pooled"].items():
            print(load, arm, {k: metrics[k] for k in (
                "output_tok_s", "short_max_gap_p95_ms", "short_over_200ms_pct", "long_ttft_p95_ms")})
        for run in summary["per_run"]:
            print(load, run["variant"], run["round"], run["diagnostics"])


if __name__ == "__main__":
    main()
