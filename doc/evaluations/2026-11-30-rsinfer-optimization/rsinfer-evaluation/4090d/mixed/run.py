"""Replay fixed HTTP arrivals against BF16 RSInfer on one GPU."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import difflib
import hashlib
import json
from pathlib import Path
import random
import shutil
import time
import urllib.request

from tests.scenarios.deploy import served

# Keep pure decode steps and bound consecutive prefill steps while decode is runnable.
POLICY = """        if view.decoding and self.prefill_streak >= 1:
            self.prefill_streak = 0
            return [Take(c.request, 1) for c in view.decoding]
"""


def make_candidate(source, target):
    shutil.copytree(source / "engine", target / "engine")
    unit = target / "engine/policies/prefill_first/unit.py"
    original = unit.read_text()
    replacements = {
        "        self.min_chunk_tokens = min_chunk_tokens\n":
            "        self.min_chunk_tokens = min_chunk_tokens\n        self.prefill_streak = 0\n",
        "        takes: list[Take] = []": POLICY + "        takes: list[Take] = []",
        "        if takes:\n            return takes\n":
            "        if takes:\n            self.prefill_streak = int(bool(view.decoding))\n"
            "            return takes\n        self.prefill_streak = 0\n",
    }
    code = original
    for before, after in replacements.items():
        assert code.count(before) == 1, f"unexpected policy source in {unit}"
        code = code.replace(before, after)
    unit.write_text(code)
    name = str(unit.relative_to(target))
    patch = difflib.unified_diff(original.splitlines(keepends=True), code.splitlines(keepends=True),
                                 f"a/{name}", f"b/{name}")
    (target.parent / "decode-interleave.patch").write_text("".join(patch))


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
                output_tokens=usage["completion_tokens"], offset_s=started-target,
                start=started, end=ended, first=times[0], token_times=times,
                text_sha256=hashlib.sha256("".join(chunks).encode()).hexdigest())


def wave(url, pool, cases):
    target = time.monotonic() + .025
    work = [pool.submit(request, url, case, target) for case in cases]
    return [future.result() for future in work]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--orders", nargs="+", default=["1024,2048,4096", "4096,2048,1024"])
    parser.add_argument("--waves", type=int, default=8)
    parser.add_argument("--cuda-graph", choices=("off", "required"), default="off")
    args = parser.parse_args()
    root = args.root.resolve()
    args.output.mkdir()
    source = root / "after"
    candidate = args.output / "candidate"
    if any("decode" in order for order in args.orders):
        make_candidate(source, candidate)
    results = []
    for round_index, order in enumerate(args.orders):
        for variant in order.split(","):
            budget = int(variant.removesuffix("decode"))
            model = root / "qwen35-2b"
            work = args.output / f"round-{round_index}-{variant}"
            with served(work, "--source", str(candidate if variant.endswith("decode") else source),
                        "--model", str(model), "--device", "cuda", "--dtype", "bf16",
                        "--cuda-graph", args.cuda_graph,
                        "--conv-dtype", "bf16", "--max-rows", "8", "--max-context", "4352",
                        "--page-size", "16", "--token-budget", str(budget),
                        "--set", "state.kv.pages=2048", "--set", "state.gdn.slots=64",
                        "--mem-fraction", "0.68", "--timeout", "180", ready_s=300) as url:
                with ThreadPoolExecutor(max_workers=8) as pool:
                    for seed in (10, 11):
                        wave(url, pool, workload(seed))
                    waves = [wave(url, pool, workload(919 + i)) for i in range(args.waves)]
            results.append(dict(round=round_index, variant=variant, cuda_graph=args.cuda_graph, waves=waves))
            pending = args.output / "data.json.tmp"
            pending.write_text(json.dumps(results, indent=2) + "\n")
            pending.replace(args.output / "data.json")
            print(round_index, variant, len(waves), flush=True)


if __name__ == "__main__":
    main()
