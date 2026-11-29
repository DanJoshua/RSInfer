"""Run the 128-in/128-out decode-serving curve on the 4090 D (module 3A)."""
import argparse
import asyncio
import hashlib
import json
from pathlib import Path
import re
import shutil
import tempfile
import time

import httpx

BUCKETS = [1, 2, 4, 8, 12, 16, 24, 32]
COLORS = ["red", "blue", "green", "pink", "gold", "white", "black", "gray"]
VARIANTS = {
    "B0": ("after", 2048, False, False),
    "B0+DirB": ("after-dirb-only", 2048, False, False),
    "C4": ("after-dirb", 4096, True, True),
}


def cases(tokenizer, concurrency, wave):
    result = []
    for row in range(concurrency):
        tag = f"trial-{concurrency}-{wave}-{row}"
        digest = hashlib.sha256(tag.encode()).hexdigest()
        answer = COLORS[int(digest[:2], 16) % len(COLORS)]
        prefix = f"{digest[:12]}: archive note. The label color is {answer}. Notes:"
        suffix = "\nWhat color is the label? Start with the color, then explain.\nAnswer:"
        count = 128 - len(tokenizer.encode(prefix + suffix).ids)
        prompt = prefix + " entry" * count + suffix
        if len(tokenizer.encode(prompt).ids) != 128:
            raise ValueError(f"the model tokenizer cannot construct a 128-token prompt for {tag}")
        result.append({"id": tag, "answer": answer, "prompt": prompt})
    return result


async def request(client, model, case, target):
    body = {"model": model, "prompt": case["prompt"], "temperature": 0, "seed": 123,
            "max_tokens": 128, "ignore_eos": True, "stream": True}
    await asyncio.sleep(max(0, target - time.monotonic()))
    start = time.monotonic()
    chunks, times = [], []
    usage, reason, done = {}, None, False
    async with client.stream("POST", "/v1/completions", json=body) as response:
        response.raise_for_status()
        async for line in response.aiter_lines():
            if not line.startswith("data: "):
                continue
            when = time.monotonic()
            raw = line[6:]
            if raw == "[DONE]":
                done = True
                break
            event = json.loads(raw)
            if "error" in event:
                raise RuntimeError(event["error"])
            if event.get("choices"):
                choice = event["choices"][0]
                chunks.append(choice["text"])
                times.append(when)
                reason = choice["finish_reason"]
            if event.get("usage"):
                usage = event["usage"]
    end = time.monotonic()
    if (not done or reason != "length" or len(times) != 128
            or (usage.get("prompt_tokens"), usage.get("completion_tokens")) != (128, 128)):
        raise RuntimeError(f"{case['id']}: done={done}, reason={reason}, {len(times)} events, {usage}")
    reply = "".join(chunks)
    match = re.search(r"\b(" + "|".join(COLORS) + r")\b", reply, re.IGNORECASE)
    pred = match.group(1).lower() if match else ""
    return {"id": case["id"], "prompt_sha256": hashlib.sha256(case["prompt"].encode()).hexdigest(),
            "answer": case["answer"], "pred": pred, "correct": pred == case["answer"],
            "text_sha256": hashlib.sha256(reply.encode()).hexdigest(), "input_tokens": 128,
            "output_tokens": 128, "offset_s": start - target, "start": start, "first": times[0],
            "end": end, "token_times": times}


async def replay(url, tokenizer, levels, n_waves):
    by_level = {}
    limits = httpx.Limits(max_connections=32, max_keepalive_connections=32)
    async with httpx.AsyncClient(base_url=url, limits=limits, timeout=180, trust_env=False) as client:
        response = await client.get("/v1/models")
        response.raise_for_status()
        model = response.json()["data"][0]["id"]
        for concurrency in levels:
            waves = []
            for wave in range(-1, n_waves):
                prompts = cases(tokenizer, concurrency, wave)
                target = time.monotonic() + .025
                rows = await asyncio.gather(*(request(client, model, item, target) for item in prompts))
                if wave >= 0:
                    waves.append(rows)
            by_level[str(concurrency)] = waves
    return by_level


def graph_info(work):
    for path in (work / "host-a/snapshots/.run").glob("worker-*/log"):
        for line in reversed(path.read_text().splitlines()):
            if "core.plan: " in line:
                graph = json.loads(line.split("core.plan: ", 1)[1])["cuda_graph"]
                if graph["mode"] != "required" or sorted(graph["buckets"]) != BUCKETS:
                    raise RuntimeError(f"unexpected CUDA graph configuration: {graph}")
                return graph
    raise RuntimeError(f"missing captured bucket record in {work}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="remote experiment root with after, after-dirb and qwen35-2b")
    parser.add_argument("output", type=Path, help="write scaling.json and service logs here")
    parser.add_argument("--waves", type=int, default=4, help="measured bursts per level per round")
    parser.add_argument("--levels", type=int, nargs="+", choices=(4, 8, 16, 32), default=[4, 8, 16, 32])
    parser.add_argument("--gdn-slots", type=int, default=128)
    args = parser.parse_args()
    if args.waves < 1 or args.gdn_slots < 5 or len(set(args.levels)) != len(args.levels):
        parser.error("positive waves, at least five GDN slots, and unique concurrency levels required")
    from tokenizers import Tokenizer
    from tests.scenarios.deploy import served

    root = args.root.resolve()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    model = root / "qwen35-2b"
    tokenizer = Tokenizer.from_file(str(model / "tokenizer.json"))
    # Keep the disabled mixed-chunk policy code identical to B0. Each of these three
    # files is the staging patch applied on top of an otherwise identical engine.
    with tempfile.TemporaryDirectory(prefix="dirb-only-", dir=output) as temp:
        isolated = Path(temp) / "after-dirb-only"
        shutil.copytree(root / "after", isolated, ignore=shutil.ignore_patterns("__pycache__", ".git", ".pytest_cache"))
        for path in ("engine/core/plan/graph.py", "engine/layers/attn/paged.py", "engine/layers/gdn/unit.py"):
            shutil.copy2(root / "after-dirb" / path, isolated / path)
        run_orders(args, root, output, model, tokenizer, served, isolated)


def run_orders(args, root, output, model, tokenizer, served, isolated):
    results = []
    for round_id, order in enumerate((list(VARIANTS), list(reversed(VARIANTS)))):
        levels = sorted(args.levels, reverse=bool(round_id))
        for variant in order:
            source, budget, mixed, overlap = VARIANTS[variant]
            work = output / f"scaling-{round_id}-{variant}"
            flags = ["--source", str(isolated if source == "after-dirb-only" else root / source),
                     "--model", str(model), "--device", "cuda",
                     "--dtype", "bf16", "--conv-dtype", "bf16", "--cuda-graph", "required",
                     "--page-size", "16", "--max-rows", "32", "--max-context", "6144",
                     "--token-budget", str(budget), "--set", "state.kv.pages=4096", "--set",
                     f"state.gdn.slots={args.gdn_slots}", "--mem-fraction", "0.72", "--timeout", "180"]
            if mixed:
                flags.extend(["--set", "policy.mixed_chunk=true"])
            if overlap:
                flags.append("--overlap")
            with served(work, *flags, ready_s=450) as url:
                graph = graph_info(work)
                data = asyncio.run(replay(url, tokenizer, levels, args.waves))
            results.append({"round": round_id, "variant": variant, "source": source, "flags": flags,
                            "cuda_graph": graph, "waves": data})
            pending = output / "scaling.json.tmp"
            pending.write_text(json.dumps(results) + "\n")
            pending.replace(output / "scaling.json")
            print(f"round={round_id}, variant={variant}, levels={levels}, waves={args.waves}", flush=True)


if __name__ == "__main__":
    main()
