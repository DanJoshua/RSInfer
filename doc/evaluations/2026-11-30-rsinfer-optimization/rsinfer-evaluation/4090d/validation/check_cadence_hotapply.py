"""Validate scheduler hot apply/rollback and deterministic BF16 replies on one live engine."""
import argparse
import asyncio
import json
from pathlib import Path
import time

import httpx

import run_poisson as bench
from run_scaling import graph_info
from tests.scenarios.deploy import cli


def worker_pids(run):
    import subprocess

    output = subprocess.check_output(["ps", "-eo", "pid,args"], text=True)
    return sorted(int(line.split()[0]) for line in output.splitlines()
                  if str(run) in line and "unit.runtime.host" in line and "worker" in line)


def signature(result):
    if result["health_status"] != 200 or any("error" in row for row in result["requests"]):
        raise ValueError("probe request failed")
    return [{k: row[k] for k in ("index", "input_tokens", "output_tokens", "text")}
            for row in result["requests"]]


async def sequential_replay(url, trace):
    async with httpx.AsyncClient(base_url=url, trust_env=False, timeout=180) as client:
        response = await client.get("/v1/models")
        response.raise_for_status()
        model = response.json()["data"][0]["id"]
        rows = []
        for case in trace:
            rows.append(await bench.stream_request(client, model, case,
                        time.monotonic() - case["offset_s"]))
        health = await client.get("/health")
    return dict(requests=rows, model=model, health_status=health.status_code)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    root, output = args.root.resolve(), args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    run = output / "hotapply-run"
    trace = bench.workload(root / "quality/arc.json", 16, 20261130)[:8]
    for i, case in enumerate(trace):
        case["offset_s"] = i * 0.04
        if case["kind"] == "short":
            case["max_tokens"] = 16
    flags = bench.serve_args(root, "C4")
    flags.extend(["--set", "sched.prefill_interval=1", "--disable-radix-cache"])
    rows = dict(probe_mode="sequential requests, fixed batch shape, radix cache disabled",
                checker_sha256=__import__("hashlib").sha256(Path(__file__).read_bytes()).hexdigest())
    with bench.served(run, *flags, ready_s=450) as url:
        graph = graph_info(run)
        before_workers = worker_pids(run)
        if not before_workers:
            raise RuntimeError("cannot identify worker process")
        rows["baseline"] = asyncio.run(sequential_replay(url, trace))
        rows["apply"] = cli("control", "apply", "--source", str(root / "after-cadence"),
                            "--run", str(run), "--json", timeout=180)
        rows["candidate"] = asyncio.run(sequential_replay(url, trace))
        rows["rollback"] = cli("control", "apply", "--source", str(root / "after-dirb"),
                               "--run", str(run), "--json", timeout=180)
        rows["restored"] = asyncio.run(sequential_replay(url, trace))
        rows["graph"] = graph
        rows["worker_pids_before"] = before_workers
        rows["worker_pids_after"] = worker_pids(run)
        rows["checks"] = dict(
            replies_identical=signature(rows["baseline"]) == signature(rows["candidate"]) == signature(rows["restored"]),
            worker_unchanged=rows["worker_pids_after"] == before_workers,
            graph_unchanged=graph_info(run) == graph,
        )
    (output / "hotapply.json").write_text(json.dumps(rows, indent=2) + "\n")
    if not all(rows["checks"].values()):
        raise AssertionError(rows["checks"])
    print(rows["checks"], flush=True)


if __name__ == "__main__":
    main()
