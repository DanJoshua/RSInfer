"""Replay the same open-loop 90 s arrival trace in both orders; checkpoint each drained run."""
import argparse
import asyncio
import hashlib
import json
from pathlib import Path
import random
import sys
import tempfile
import time

import httpx

BENCH = Path(__file__).resolve().parents[1]
# In the existing remote setup run_mixed_qa.py lives in the experiment root.
sys.path.extend([str(BENCH / "mixed"), str(BENCH)])
from run_mixed_qa import extract_choice, load_arc_pool, make_retrieval
from tests.scenarios.deploy import served

RATES = {"medium": 2.0, "high": 3.5, "stress12": 12.0}
ORDERS = (("B0", "B1", "C4"), ("C4", "B1", "B0"))
SOURCES = {"B0": "after", "B1": "after-mixed", "C4": "after-dirb"}
DURATION = 90
WINDOW = (15, 75)


def unique_arc(arc_path):
    seen = set()
    for seed in range(26111558, 26111658):
        for item in load_arc_pool(arc_path, seed=seed):
            if item["id"] not in seen:
                seen.add(item["id"])
                yield item


def workload(arc_path, rate, seed):
    arrival_rng = random.Random(seed)
    kind_rng = random.Random(seed + 1)
    content_rng = random.Random(seed + 2)
    arc = unique_arc(arc_path)
    trace = []
    offset = arrival_rng.expovariate(rate)
    while offset < DURATION:
        index = len(trace)
        if kind_rng.random() < 0.60:
            kind, max_tokens = "short", 96
            item = next(arc)
        else:
            kind, max_tokens = "long", 16
            # This template encodes to 71 + 26 * records on the pinned Qwen tokenizer.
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
        # Enforce a wall-clock limit even if a broken stream continues yielding bytes.
        async with asyncio.timeout(180):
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
                if case["kind"] == "long" and not 2500 <= row["input_tokens"] <= 5100:
                    raise ValueError(f"retrieval input out of planned range: {row['input_tokens']}")
                row["output_tokens"] = usage["completion_tokens"]
                row["text"] = "".join(chunks)
                row["pred"] = extract_choice(row["text"])
                row["correct"] = row["pred"] == case["answer"]
    except (TimeoutError, httpx.HTTPError, ValueError, KeyError, IndexError) as exc:
        row["error"] = f"{type(exc).__name__}: {exc}"
    row["end_s"] = time.monotonic() - origin
    return row


async def replay(url, trace):
    limits = httpx.Limits(max_connections=None, max_keepalive_connections=32)
    async with httpx.AsyncClient(base_url=url, limits=limits, trust_env=False, timeout=180) as client:
        models = await client.get("/v1/models")
        models.raise_for_status()
        model = models.json()["data"][0]["id"]
        origin = time.monotonic() + 0.1
        rows = await asyncio.gather(*(stream_request(client, model, case, origin) for case in trace))
        health = await client.get("/health")
        return dict(requests=rows, health_status=health.status_code, model=model)


def serve_args(root, variant, candidate_source=None):
    source = candidate_source if variant == "SyncFree" else SOURCES[variant]
    args = ["--source", str(root / source), "--model", str(root / "qwen35-2b"),
            "--device", "cuda", "--dtype", "bf16", "--conv-dtype", "bf16", "--cuda-graph", "required",
            "--max-rows", "32", "--max-context", "6144", "--page-size", "16",
            "--set", "state.kv.pages=4096", "--set", "state.gdn.slots=128",
            "--mem-fraction", "0.72", "--timeout", "180",
            "--token-budget", "2048" if variant == "B0" else "4096"]
    if variant != "B0":
        args.extend(["--overlap", "--set", f"policy.mixed_chunk={'true' if variant in ('C4', 'SyncFree') else 'false'}"])
    return args


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="experiment root with quality/arc.json, source snapshots and weights")
    parser.add_argument("output", type=Path)
    parser.add_argument("--load", choices=RATES, required=True)
    parser.add_argument("--seed", type=int, default=20261129)
    parser.add_argument("--compare-c4", metavar="SOURCE", help="compare C4 against another source with identical C4 settings")
    parser.add_argument("--preview", action="store_true", help="print trace statistics without starting a server")
    args = parser.parse_args()
    root, output = args.root.resolve(), args.output.resolve()
    rate = RATES[args.load]
    trace = workload(root / "quality/arc.json", rate, args.seed)
    manifest = [{k: v for k, v in item.items() if k != "prompt"} for item in trace]
    trace_hash = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
    print(dict(trace_sha256=trace_hash, requests=len(trace), short=sum(c["kind"] == "short" for c in trace),
               steady_arrivals=sum(WINDOW[0] <= c["offset_s"] < WINDOW[1] for c in trace)), flush=True)
    if args.preview:
        return
    output.mkdir(exist_ok=True, parents=True)
    path = output / f"poisson-{args.load}.json"
    raw = dict(load=args.load, rate=rate, seed=args.seed, duration_s=DURATION, window_s=WINDOW,
               trace_sha256=trace_hash, trace=manifest, runs=[])
    if args.compare_c4:
        raw["candidate_source"] = str((root / args.compare_c4).resolve())
    if path.exists():
        raw = json.loads(path.read_text())
        expected_source = str((root / args.compare_c4).resolve()) if args.compare_c4 else None
        if raw.get("candidate_source") != expected_source:
            raise ValueError(f"{path} belongs to a different source comparison")
        if raw["trace_sha256"] != trace_hash or tuple(raw["window_s"]) != WINDOW:
            raise ValueError(f"{path} has a different trace or observation window")
    completed = {(r["round"], r["variant"]) for r in raw["runs"]}
    if any(row.get("error") for run in raw["runs"] for row in run["requests"]):
        raise ValueError(f"{path} contains a failed run; preserve it and use a fresh output directory")
    orders = (("B1", "C4"), ("C4", "B1")) if args.load == "stress12" else ORDERS
    if args.compare_c4:
        orders = (("C4", "SyncFree"), ("SyncFree", "C4"))
    for iteration, order in enumerate(orders):
        for variant in order:
            if (iteration, variant) in completed:
                continue
            launch = serve_args(root, variant, args.compare_c4)
            run_dir = Path(tempfile.mkdtemp(prefix=f"poisson-{args.load}-r{iteration}-{variant}-", dir=output)) / "run"
            print(run_dir, flush=True)
            with served(run_dir, *launch, ready_s=450) as url:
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
