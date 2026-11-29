"""Replay fixed HTTP arrivals against BF16 RSInfer on one GPU, comparing prefill_first vs mixed_chunk."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import random
import time
import urllib.request

from tests.scenarios.deploy import served


def workload(seed):
    rng = random.Random(seed)
    cases = [("short", 64, 0.0), ("short", 96, 0.0), ("short", 128, 0.0),
             ("long", 2048, .18), ("long", 3072, .28), ("long", 3968, .38),
             ("long", 2304, .48)]
    return [(kind, size, offset, " ".join(rng.choices(
        "green blue black orange red white silver small large early late above under".split(), k=size
    ))) for kind, size, offset in cases]


def request(url, case, target):
    kind, words, offset, prompt = case
    payload = json.dumps({"model": "Qwen3.8-27B", "prompt": prompt, "temperature": 0,
                          "seed": 123, "max_tokens": 96 if kind == "short" else 16,
                          "ignore_eos": True, "stream": True}).encode()
    req = urllib.request.Request(url + "/v1/completions", data=payload,
                                 headers={"Content-Type": "application/json"})
    time.sleep(max(0, target + offset - time.monotonic()))
    started = time.monotonic()
    times, chunks = [], []
    done = False
    usage = None
    with urllib.request.urlopen(req, timeout=120) as response:
        for line in response:
            if not line.startswith(b"data: "):
                continue
            raw = line[6:].strip()
            if raw == b"[DONE]":
                done = True
                break
            event = json.loads(raw)
            if "error" in event:
                raise RuntimeError(event["error"])
            if event.get("choices"):
                times.append(time.monotonic())
                chunks.append(event["choices"][0]["text"])
            if event.get("usage"):
                usage = event["usage"]
    ended = time.monotonic()
    assert done and usage and usage["completion_tokens"] == (96 if kind == "short" else 16), usage
    assert len(times) == usage["completion_tokens"], (len(times), usage)
    return dict(kind=kind, words=words, input_tokens=usage["prompt_tokens"],
                output_tokens=usage["completion_tokens"], offset_s=started - target,
                start=started, end=ended, first=times[0], token_times=times,
                text_sha256=hashlib.sha256("".join(chunks).encode()).hexdigest())


def wave(url, pool, cases):
    target = time.monotonic() + .025
    work = [pool.submit(request, url, case, target) for case in cases]
    return [future.result() for future in work]


def parse_variant(variant: str) -> tuple[int, bool, bool]:
    overlap = False
    if variant.endswith("+ov"):
        overlap = True
        variant = variant[:-3]
    mixed = False
    if variant.endswith("mixed"):
        mixed = True
        variant = variant[:-5]
    return int(variant), mixed, overlap


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--source-dir", default="after-mixed")
    parser.add_argument("--orders", nargs="+",
                        default=["2048,2048mixed,4096,4096mixed", "4096mixed,4096,2048mixed,2048"])
    parser.add_argument("--waves", type=int, default=8)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--cuda-graph", choices=("off", "required"), default="required")
    args = parser.parse_args()
    root = args.root.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    source = root / args.source_dir
    results = []
    for round_index, order in enumerate(args.orders):
        for variant in order.split(","):
            budget, mixed, overlap = parse_variant(variant)
            model = root / "qwen35-2b"
            work = args.output / f"round-{round_index}-{variant}"
            extra = ["--set", f"policy.mixed_chunk={'true' if mixed else 'false'}"]
            if overlap:
                extra.append("--overlap")
            with served(work, "--source", str(source),
                        "--model", str(model), "--device", "cuda", "--dtype", "bf16",
                        "--cuda-graph", args.cuda_graph,
                        "--conv-dtype", "bf16", "--max-rows", "8", "--max-context", "4352",
                        "--page-size", "16", "--token-budget", str(budget),
                        "--set", "state.kv.pages=2048", "--set", "state.gdn.slots=64",
                        "--mem-fraction", "0.68", "--timeout", "180", *extra, ready_s=300) as url:
                with ThreadPoolExecutor(max_workers=8) as pool:
                    for seed in range(10, 10 + args.warmup):
                        wave(url, pool, workload(seed))
                    waves = [wave(url, pool, workload(919 + i)) for i in range(args.waves)]
            results.append(dict(round=round_index, variant=variant, cuda_graph=args.cuda_graph, waves=waves))
            pending = args.output / "data.json.tmp"
            pending.write_text(json.dumps(results, indent=2) + "\n")
            pending.replace(args.output / "data.json")
            print(round_index, variant, len(waves), flush=True)


if __name__ == "__main__":
    main()
