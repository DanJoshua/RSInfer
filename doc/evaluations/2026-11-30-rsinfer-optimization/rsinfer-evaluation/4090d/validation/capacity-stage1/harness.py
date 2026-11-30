"""Compare fixed-configuration scheduling/staging arms on open-loop mixed traffic.

Reuses the pinned workload and SSE recorder from run_poisson.py. Short independent
scouts locate overload before a separately seeded, reverse-order ablation run.
"""
import argparse
import asyncio
import hashlib
import json
from pathlib import Path
import resource
import tempfile
import time

import run_poisson as bench
from run_scaling import graph_info

ARMS = {
    "B1": ("after-mixed", False),
    "A": ("after-mixed", True),
    "B": ("after-dirb", False),
    "C4": ("after-dirb", True),
}


def digest_tree(source):
    h = hashlib.sha256()
    for path in sorted((source / "engine").rglob("*")):
        if path.is_file() and "__pycache__" not in path.parts:
            h.update(str(path.relative_to(source)).encode() + b"\0")
            h.update(path.read_bytes())
    return h.hexdigest()


def source_differences(root):
    trees = []
    for name in ("after-mixed", "after-dirb"):
        trees.append({str(p.relative_to(root / name)): p.read_bytes()
                      for p in (root / name / "engine").rglob("*")
                      if p.is_file() and "__pycache__" not in p.parts})
    changed = sorted(k for k in trees[0].keys() | trees[1].keys()
                     if trees[0].get(k) != trees[1].get(k))
    expected = ["engine/core/plan/graph.py", "engine/layers/attn/paged.py",
                "engine/layers/gdn/unit.py"]
    if changed != expected:
        raise ValueError(f"staging source arms differ outside the planned patch: {changed}")
    return changed


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False) + "\n")
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--rates", type=float, nargs="+", required=True)
    parser.add_argument("--arms", choices=ARMS, nargs="+", default=list(ARMS))
    parser.add_argument("--duration", type=int, default=45)
    parser.add_argument("--window", type=int, nargs=2, default=[10, 40])
    parser.add_argument("--rounds", type=int, choices=(1, 2), default=2)
    parser.add_argument("--seed", type=int, default=20261130)
    parser.add_argument("--gdn-slots", type=int, default=128)
    parser.add_argument("--token-budget", type=int, default=4096)
    parser.add_argument("--preview", action="store_true")
    args = parser.parse_args()
    lo, hi = args.window
    if (not 0 <= lo < hi <= args.duration or (hi - lo) % 10
            or any(rate <= 0 for rate in args.rates)
            or len(set(args.rates)) != len(args.rates)
            or len(set(args.arms)) != len(args.arms)):
        parser.error("positive unique rates/arms and a valid window divisible by 10 s required")
    if args.gdn_slots < 5 or args.token_budget < 1:
        parser.error("at least five GDN slots and a positive token budget required")
    root, output = args.root.resolve(), args.output.resolve()
    bench.DURATION, bench.WINDOW = args.duration, tuple(args.window)
    differences = source_differences(root)
    hashes = {name: digest_tree(root / name) for name in ("after-mixed", "after-dirb")}
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    desired = 65536 if hard == resource.RLIM_INFINITY else min(65536, hard)
    if soft < desired:
        resource.setrlimit(resource.RLIMIT_NOFILE, (desired, hard))
    metadata = dict(seed=args.seed, duration_s=args.duration, window_s=args.window,
                    arms=args.arms, rounds=args.rounds, gdn_slots=args.gdn_slots,
                    token_budget=args.token_budget, source_hashes=hashes,
                    source_differences=differences, nofile=list(resource.getrlimit(resource.RLIMIT_NOFILE)),
                    harness_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    output.mkdir(parents=True, exist_ok=True)
    for rate in args.rates:
        trace = bench.workload(root / "quality/arc.json", rate, args.seed)
        manifest = [{k: v for k, v in case.items() if k != "prompt"} for case in trace]
        trace_hash = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
        if args.preview:
            print(dict(rate=rate, requests=len(trace), trace_sha256=trace_hash,
                       short=sum(c["kind"] == "short" for c in trace), **metadata), flush=True)
            continue
        path = output / f"capacity-{rate:g}.json"
        raw = dict(load=f"capacity-{rate:g}", rate=rate, trace_sha256=trace_hash,
                   trace=manifest, runs=[], **metadata)
        if path.exists():
            previous = json.loads(path.read_text())
            if {k: v for k, v in previous.items() if k != "runs"} != {k: v for k, v in raw.items() if k != "runs"}:
                raise ValueError(f"existing result has a different experiment definition: {path}")
            raw = previous
        completed = {(run["round"], run["variant"]) for run in raw["runs"]}
        for iteration in range(args.rounds):
            order = args.arms if iteration % 2 == 0 else args.arms[::-1]
            for arm in order:
                if (iteration, arm) in completed:
                    continue
                source, mixed = ARMS[arm]
                flags = bench.serve_args(root, "C4" if mixed else "B1")
                flags[flags.index("--source") + 1] = str(root / source)
                flags[flags.index("--token-budget") + 1] = str(args.token_budget)
                flags[flags.index("state.gdn.slots=128")] = f"state.gdn.slots={args.gdn_slots}"
                run_dir = Path(tempfile.mkdtemp(prefix=f"capacity-{rate:g}-r{iteration}-{arm}-", dir=output)) / "run"
                print(dict(rate=rate, round=iteration, arm=arm, run_dir=str(run_dir),
                           requests=len(trace), nofile=metadata["nofile"]), flush=True)
                start = time.monotonic()
                with bench.served(run_dir, *flags, ready_s=450) as url:
                    graph = graph_info(run_dir)
                    result = asyncio.run(bench.replay(url, trace))
                raw["runs"].append(dict(round=iteration, variant=arm, args=flags,
                                        run_dir=str(run_dir), graph=graph,
                                        elapsed_with_startup_s=time.monotonic() - start, **result))
                write_json(path, raw)
                failures = [row for row in result["requests"] if "error" in row]
                print(dict(rate=rate, round=iteration, arm=arm, done=True,
                           failures=len(failures), health_status=result["health_status"]), flush=True)
                if result["health_status"] != 200:
                    raise RuntimeError(f"engine unhealthy; partial results saved to {path}")


if __name__ == "__main__":
    main()
