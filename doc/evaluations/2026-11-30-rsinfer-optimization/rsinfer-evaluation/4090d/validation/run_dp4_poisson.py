"""4-GPU DP open-loop 90 s Poisson mixed-arrival stress test (B1 vs C4, counterbalanced)."""
import argparse
import asyncio
import hashlib
import itertools
import json
from pathlib import Path
import random
import sys
import tempfile
import time

import httpx

BENCH = Path(__file__).resolve().parents[1]
sys.path.extend([str(BENCH / "mixed"), str(BENCH)])
from run_mixed_qa import extract_choice, load_arc_pool, make_retrieval
from tests.scenarios.deploy import served

SOURCES = {"B1": "after-mixed", "C4": "after-dirb"}
DURATION = 90
WINDOW = (15, 75)


def unique_arc_cycle(arc_path):
    items = []
    seen = set()
    for seed in range(26111558, 26111758):
        for item in load_arc_pool(arc_path, seed=seed):
            if item["id"] not in seen:
                seen.add(item["id"])
                items.append(item)
    return itertools.cycle(items)


def workload(arc_path, rate, seed):
    arrival_rng = random.Random(seed)
    kind_rng = random.Random(seed + 1)
    content_rng = random.Random(seed + 2)
    arc = unique_arc_cycle(arc_path)
    trace = []
    offset = arrival_rng.expovariate(rate)
    while offset < DURATION:
        index = len(trace)
        if kind_rng.random() < 0.60:
            kind, max_tokens = "short", 96
            item = next(arc)
        else:
            kind, max_tokens = "long", 16
            n_records = content_rng.randint(94, 193)
            item = make_retrieval(content_rng, index, n_records)
        trace.append(dict(index=index, offset_s=offset, kind=kind, max_tokens=max_tokens,
                          prompt_sha256=hashlib.sha256(item["prompt"].encode()).hexdigest(), **item))
        offset += arrival_rng.expovariate(rate)
    return trace


async def stream_request(client, model, case, origin):
    await asyncio.sleep(max(0, origin + case["offset_s"] - time.monotonic()))
    started = time.monotonic() - origin
    times, chunks = [], []
    row = dict(index=case["index"], start_s=started, token_times_s=times)
    body = dict(model=model, prompt=case["prompt"], temperature=0, seed=123,
                max_tokens=case["max_tokens"], ignore_eos=True, stream=True)
    try:
        async with asyncio.timeout(240):
            async with client.stream("POST", "/v1/completions", json=body) as response:
                row["http_status"] = response.status_code
                if response.status_code != 200:
                    raise ValueError((await response.aread()).decode()[:1000])
                done = False
                usage = None
                async for line in response.aiter_lines():
                    if not line.startswith("data: "):
                        continue
                    raw = line[6:]
                    if raw == "[DONE]":
                        done = True
                        break
                    event = json.loads(raw)
                    if "error" in event:
                        raise ValueError(event["error"])
                    if event.get("choices"):
                        times.append(time.monotonic() - origin)
                        chunks.append(event["choices"][0]["text"])
                    if event.get("usage"):
                        usage = event["usage"]
                if not done or not usage or usage["completion_tokens"] != case["max_tokens"] or len(times) != case["max_tokens"]:
                    raise ValueError(f"incomplete stream: done={done}, usage={usage}, events={len(times)}")
                row["input_tokens"] = usage["prompt_tokens"]
                row["output_tokens"] = usage["completion_tokens"]
                row["text"] = "".join(chunks)
                row["pred"] = extract_choice(row["text"])
                row["correct"] = row["pred"] == case["answer"]
    except (TimeoutError, httpx.HTTPError, ValueError, KeyError, IndexError) as exc:
        row["error"] = f"{type(exc).__name__}: {exc}"
    row["end_s"] = time.monotonic() - origin
    return row


async def replay(url, trace):
    limits = httpx.Limits(max_connections=None, max_keepalive_connections=128)
    async with httpx.AsyncClient(base_url=url, limits=limits, trust_env=False, timeout=240) as client:
        models = await client.get("/v1/models")
        models.raise_for_status()
        model = models.json()["data"][0]["id"]
        origin = time.monotonic() + 0.2
        rows = await asyncio.gather(*(stream_request(client, model, case, origin) for case in trace))
        health = await client.get("/health")
        return dict(requests=rows, health_status=health.status_code, model=model)


def serve_args(root, variant, gpus):
    args = ["--source", str(root / SOURCES[variant]), "--model", str(root / "qwen35-2b"),
            "--device", "cuda", "--gpus", gpus,
            "--dtype", "bf16", "--conv-dtype", "bf16", "--cuda-graph", "required",
            "--max-rows", "32", "--max-context", "6144", "--page-size", "16",
            "--set", "state.kv.pages=4096", "--set", "state.gdn.slots=160",
            "--mem-fraction", "0.72", "--timeout", "240",
            "--token-budget", "4096", "--overlap",
            "--set", "sched.balance_prefill=true",
            "--set", "sched.overlap_lead_s=0.025",
            "--set", f"policy.mixed_chunk={'true' if variant == 'C4' else 'false'}"]
    return args


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--gpus", default="0,1,2,3")
    parser.add_argument("--rate", type=float, default=36.0)
    parser.add_argument("--seed", type=int, default=20261130)
    args = parser.parse_args()
    root, output = args.root.resolve(), args.output.resolve()
    trace = workload(root / "quality/arc.json", args.rate, args.seed)
    manifest = [{k: v for k, v in item.items() if k != "prompt"} for item in trace]
    trace_hash = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
    print(dict(trace_sha256=trace_hash, requests=len(trace), short=sum(c["kind"] == "short" for c in trace),
               steady_arrivals=sum(WINDOW[0] <= c["offset_s"] < WINDOW[1] for c in trace)), flush=True)
    output.mkdir(exist_ok=True, parents=True)
    path = output / f"dp4-poisson-{int(args.rate)}.json"
    raw = dict(load=f"dp4-stress{int(args.rate)}", rate=args.rate, seed=args.seed,
               duration_s=DURATION, window_s=WINDOW, trace_sha256=trace_hash, trace=manifest, runs=[])
    orders = (("B1", "C4"), ("C4", "B1"))
    for iteration, order in enumerate(orders):
        for variant in order:
            launch = serve_args(root, variant, args.gpus)
            run_dir = Path(tempfile.mkdtemp(prefix=f"dp4-poisson-r{iteration}-{variant}-", dir=output)) / "run"
            print(run_dir, flush=True)
            with served(run_dir, *launch, ready_s=600) as url:
                result = asyncio.run(replay(url, trace))
            raw["runs"].append(dict(round=iteration, variant=variant, args=launch,
                                    run_dir=str(run_dir), **result))
            tmp = path.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(raw, ensure_ascii=False) + "\n")
            tmp.replace(path)
            failures = [r for r in result["requests"] if "error" in r]
            print(iteration, variant, len(result["requests"]), "failures", len(failures), flush=True)
            if failures or result["health_status"] != 200:
                raise RuntimeError(f"unhealthy run saved to {path}: {failures[:1]}; health={result['health_status']}")


if __name__ == "__main__":
    main()
