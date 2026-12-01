"""Counterbalanced control apply A/B on a single 4090 D with full Qwen3.5-2B.

Run "python bench_control_apply.py ROOT OUTPUT" after sourcing ROOT/env.sh.
Both source trees contain engine/. The deployment CLI and scenario helpers are
shared by all arms. Recompute the summary from the saved raw file with
"python bench_control_apply.py ROOT OUTPUT --summarize-only".
"""

import argparse
import hashlib
import json
import math
import os
import platform
import shutil
import sqlite3
import statistics
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path

POLICY = "engine/policies/prefill_first/unit.py"
KEY = "policy.mixed_chunk"
ORDERS = [("optimized", "baseline"), ("baseline", "optimized")]
PROBES = 191  # Each direction has the same offered workload even when a switch finishes early.


def write_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False) + "\n")
    tmp.replace(path)


def tree_hashes(source):
    return {str(p.relative_to(source)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted((source / "engine").rglob("*"))
            if p.is_file() and "__pycache__" not in p.parts and p.suffix != ".pyc"}


def check_sources(sources):
    trees = {name: tree_hashes(source) for name, source in sources.items()}
    a, b = trees["baseline"], trees["optimized"]
    changed = sorted(p for p in a.keys() | b.keys() if a.get(p) != b.get(p))
    if not changed or any(not (p.startswith(("engine/core/manifest/", "engine/core/deps/"))
                               or p == "engine/core/sourcetree.py") for p in changed):
        raise ValueError(f"unexpected baseline/optimized source delta: {changed}")
    return changed, {name: hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()
                     for name, files in trees.items()}


def journal(run, cmd):
    """Commit phase timings at full precision. Dry runs end before the coordinator sets them."""
    cid = (cmd["reply"] or {}).get("change_id")
    if cid is None:
        return {}
    db = run / "control/events.sqlite"
    with closing(sqlite3.connect(f"{db.as_uri()}?mode=ro", uri=True)) as connection:
        row = connection.execute("SELECT status, timings_json, created_at, finished_at "
                                 "FROM changes WHERE id = ?", (cid,)).fetchone()
    if row is None or row[3] is None:
        raise ValueError(f"missing finished change {cid} in {db}")
    status, timings, start, end = row
    return dict(status=status, timings_s=json.loads(timings), created_at=start, finished_at=end)


def datapoint(run, cmd):
    return dict(command=cmd, journal=journal(run, cmd), wall_s=cmd["end_s"] - cmd["start_s"])


def reloads(cmd):
    return {(proc.split("/")[1], unit)
            for proc, actions in (cmd["reply"] or {}).get("processes", {}).items()
            for unit in actions.get("reload", [])}


def planned_reload(cmd, expected, status="planned"):
    reply = cmd["reply"] or {}
    return (cmd["rc"] == 0 and reply.get("status") == status and reloads(cmd) == expected
            and not any(reply.get(k) for k in ("restart_engine", "restarted", "spawn", "stop"))
            and not any(any(p.get(k) for k in ("restart", "add", "remove", "stage"))
                        for p in reply.get("processes", {}).values()))


def live_config(cmd, target, status="committed"):
    reply = cmd["reply"] or {}
    return (cmd["rc"] == 0 and reply.get("status") == status
            and not any(reply.get(k) for k in ("restart_engine", "restarted", "spawn", "stop"))
            and list(reply.get("processes", {}).values()) == [{"config": {KEY: target}}])


def probe_counts(switch):
    start, end = (switch["command"][k] for k in ("start_s", "end_s"))
    return dict(total=len(switch["probes"]),
                failures=sum(bool(p.get("error")) for p in switch["probes"]),
                started_during_cli=sum(start <= p["start_s"] < end for p in switch["probes"]),
                overlapping_cli=sum(p["start_s"] < end and p["end_s"] > start for p in switch["probes"]))


def snapshot(m, run):
    return dict(pids=m.pid_map(run), cuda_graph=m.plan_records(run))


def stable(before, after):
    return (bool(before["pids"]) and all(before["pids"].values())
            and bool(before["cuda_graph"]) and bool(before["cuda_graph"][-1]["buckets"])
            and before == after)


def self_update(m, run, candidate, url):
    before = snapshot(m, run)
    dry = m.control(run, "apply", "--source", str(candidate), "--dry-run")
    expected = {("control", "core.manifest"), ("control", "core.deps")}
    result = dict(before=before, dry_run=dry, scope_ok=planned_reload(dry, expected))
    if result["scope_ok"]:
        commit = m.control(run, "apply", "--source", str(candidate))
        result.update(commit=commit, commit_ok=planned_reload(commit, expected, "committed"))
        if result["commit_ok"]:
            # Warm the newly loaded units before committing the same live setting.
            plan = m.control(run, "apply", "--config", json.dumps({KEY: True}), "--dry-run")
            toggle = m.control(run, "apply", "--config", json.dumps({KEY: True}))
            request = m.stream(url, dict(id="post-update", prompt="Say hello.", output=4))
            result.update(config_dry_run=datapoint(run, plan), config_apply=datapoint(run, toggle),
                          request=request, usable=(live_config(plan, True, "planned")
                                                   and live_config(toggle, True) and not request.get("error")))
    after = snapshot(m, run)
    result.update(after=after, stable=stable(before, after))
    return result


def run_arm(m, model, sources, output, round_, variant):
    source = sources[variant]
    run = Path(tempfile.mkdtemp(prefix=f"r{round_}-{variant}-", dir=output)) / "run"
    flags = ["--source", str(source), "--model", str(model), "--device", "cuda",
             "--dtype", "bf16", "--conv-dtype", "bf16", "--cuda-graph", "required",
             "--max-rows", "8", "--max-context", "6144", "--token-budget", "4096", "--overlap",
             "--page-size", "16", "--set", "state.kv.pages=2048", "--set", "state.gdn.slots=96",
             "--set", f"{KEY}=false", "--mem-fraction", "0.68", "--timeout", "180"]
    data = dict(round=round_, variant=variant, run=str(run), flags=flags, idle=[], source=[], switches=[])
    # Three round trips in the first block, two in the reversed block.
    samples = range(3) if round_ == 0 else range(3, 5)
    with m.served(run, *flags, ready_s=450) as url, ThreadPoolExecutor(max_workers=12) as pool:
        data["before"] = snapshot(m, run)
        warm = m.stream(url, dict(id="warmup", prompt="Say hello.", output=32))
        if warm.get("error"):
            raise ValueError(warm)
        data["warmup"] = warm
        for i in samples:
            for target in (True, False):
                cmd = m.control(run, "apply", "--config", json.dumps({KEY: target}))
                data["idle"].append(dict(sample=i, target=target, ok=live_config(cmd, target), **datapoint(run, cmd)))
        check = m.control(run, "check", "--config", json.dumps({KEY: True}))
        dry = m.control(run, "apply", "--config", json.dumps({KEY: True}), "--dry-run")
        data["check"] = dict(ok=(check["rc"] == 0 and bool((check["reply"] or {}).get("candidate"))
                                 and check["reply"]["candidate"] == (dry["reply"] or {}).get("identity", {}).get("new")),
                             **datapoint(run, check))
        data["config_dry_run"] = dict(ok=live_config(dry, True, "planned"), **datapoint(run, dry))
        for target in (True, False):
            switch = m.live_switch(url, run, target, pool, probe_count=PROBES)
            switch["counts"] = probe_counts(switch)
            switch["measurement"] = datapoint(run, switch["command"])
            data["switches"].append(switch)
        with tempfile.TemporaryDirectory(prefix="candidate-", dir=run.parent) as tmp:
            staged = Path(tmp)
            shutil.copytree(source / "engine", staged / "engine", ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
            path = staged / POLICY
            original = path.read_bytes()
            for i in samples:
                # Distinct hashes disallow accidental full-result cache hits across the five samples.
                candidate = original + f"\n# Control apply benchmark sample {i}.\n".encode()
                path.write_bytes(candidate)
                cmd = m.control(run, "apply", "--source", str(staged), "--dry-run")
                data["source"].append(dict(sample=i, file=POLICY, sha256=hashlib.sha256(candidate).hexdigest(),
                                           ok=planned_reload(cmd, {("sched", "policies.prefill_first")}),
                                           **datapoint(run, cmd)))
        data["after"] = snapshot(m, run)
        if variant == "baseline" and round_ == 1:
            data["self_update"] = self_update(m, run, sources["optimized"], url)
    return data


def stats(values):
    values = sorted(values)
    if not values:
        return None
    return dict(n=len(values), median=statistics.median(values),
                p95=values[math.ceil(0.95 * len(values)) - 1], max=values[-1])


def summarize(raw):
    result = dict(variants={}, median_speedup={}, p95_method="nearest-rank")
    for variant in ("baseline", "optimized"):
        runs = [r for r in raw["runs"] if r["variant"] == variant]
        idle = [item for r in runs for item in r["idle"]]
        source = [item for r in runs for item in r["source"]]
        switches = [s for r in runs for s in r["switches"]]
        scenarios = dict(idle=idle, idle_on=[i for i in idle if i["target"]],
                         idle_off=[i for i in idle if not i["target"]],
                         streaming=[s["measurement"] for s in switches], source=source,
                         check=[r["check"] for r in runs], config_dry_run=[r["config_dry_run"] for r in runs])
        groups = {}
        for name, rows in scenarios.items():
            groups[name] = dict(wall_s=stats(r["wall_s"] for r in rows))
            if name in ("source", "config_dry_run"):
                # Includes the begin commit and serialization of the plan inside finish.
                groups[name]["planned_server_s"] = stats(j["finished_at"] - j["created_at"]
                                                        for r in rows if (j := r["journal"]).get("status") == "planned")
            elif name != "check":
                groups[name]["check_plan_s"] = stats(j["timings_s"]["check+plan"] for r in rows
                                                    if (j := r["journal"]).get("status") == "committed")
        checks = dict(complete_design=len(runs) == 2 and len(idle) == 10 and len(source) == 5 and len(switches) == 4,
                      idle=all(r["ok"] for r in idle), source=all(r["ok"] for r in source),
                      check_and_dry_run=all(r["check"]["ok"] and r["config_dry_run"]["ok"] for r in runs),
                      stable=all(stable(r["before"], r["after"]) for r in runs),
                      live=all(live_config(s["command"], s["target"])
                               and all(v for k, v in s["checks"].items() if k != "under_one_second")
                               and s["counts"]["total"] == PROBES for s in switches))
        result["variants"][variant] = dict(metrics=groups, checks=checks,
                                           probes={k: sum(s["counts"][k] for s in switches)
                                                   for k in ("total", "failures", "started_during_cli", "overlapping_cli")})
    for name, group in result["variants"]["baseline"]["metrics"].items():
        b = result["variants"]["optimized"]["metrics"][name]
        result["median_speedup"][name] = {key: val["median"] / b[key]["median"] for key, val in group.items()
                                          if val and b[key] and b[key]["median"] > 0}
    hot = next((r["self_update"] for r in raw["runs"] if "self_update" in r), {})
    result["self_update_checks"] = {k: hot.get(k, False) for k in ("scope_ok", "commit_ok", "usable", "stable")}
    result["passed"] = (all(all(v["checks"].values()) for v in result["variants"].values())
                        and all(result["self_update_checks"].values()))
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--baseline", default="after-dirb")
    p.add_argument("--optimized", default="control-apply-20261130/candidate")
    p.add_argument("--model", default="qwen35-2b")
    p.add_argument("--summarize-only", action="store_true")
    args = p.parse_args()
    root, output = args.root.resolve(), args.output.resolve()
    raw_path = output / "control-apply-ab.json"
    summary_path = output / "control-apply-summary.json"
    if args.summarize_only:
        result = summarize(json.loads(raw_path.read_text()))
        write_json(summary_path, result)
        return 0 if result["passed"] else 1
    sources = {v: root / getattr(args, v) for v in ("baseline", "optimized")}
    changed, digests = check_sources(sources)
    model = root / args.model
    if not any(model.glob("*.safetensors")):
        raise ValueError(f"full model weights required at {model}")
    # Keep one deployment CLI for both variants. Pick the experiment's scenario helper
    # from PYTHONPATH, falling back to a full baseline checkout.
    sys.path.extend([str(sources["baseline"]), str(sources["baseline"] / "engine")])
    import test_mechanisms as m

    output.mkdir(parents=True, exist_ok=True)
    if raw_path.exists():
        p.error(f"result already exists: {raw_path}; use a fresh output directory")
    gpu = subprocess.check_output(["nvidia-smi", "--query-gpu=index,uuid,name,driver_version,memory.total",
                                   "--format=csv"], text=True).splitlines()
    raw = dict(orders=ORDERS, changed_paths=changed, tree_sha256=digests, model=str(model),
               model_config=json.loads((model / "config.json").read_bytes()), gpu=gpu,
               cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"), python=platform.python_version(),
               cli=str(m.CLI), probe_interval_s=0.025, probes_per_switch=PROBES,
               harness_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
               mechanisms_sha256=hashlib.sha256(Path(m.__file__).read_bytes()).hexdigest(), runs=[])
    write_json(raw_path, raw)
    for round_, order in enumerate(ORDERS):
        for variant in order:
            print(f"Starting round {round_ + 1}, {variant}", flush=True)
            raw["runs"].append(run_arm(m, model, sources, output, round_, variant))
            write_json(raw_path, raw)
            write_json(summary_path, summarize(raw))
    result = summarize(raw)
    print(json.dumps(result, indent=2))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
