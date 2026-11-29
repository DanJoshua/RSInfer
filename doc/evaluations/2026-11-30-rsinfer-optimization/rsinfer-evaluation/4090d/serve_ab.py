"""A/B RSInfer HTTP serving on one GPU using the same fixed Qwen checkpoint."""
import argparse
import hashlib
import json
import random
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import median

from chunked_serving import request
from stages.summarize import read_events
from tests.scenarios.deploy import served


def words(seed, length):
    rng = random.Random(seed)
    return " ".join(f"w{rng.randrange(16000, 240000)}" for _ in range(length))


def run_waves(url, pool, waves, completion):
    records = []
    began = time.monotonic_ns()
    for inputs in waves:
        futures = [pool.submit(request, url, prompt, completion, 300) for prompt in inputs]
        for prompt, future in zip(inputs, futures, strict=True):
            entry = future.result()
            entry["prompt_tokens"] = prompt.count(" ") + 1
            entry["output"] = hashlib.sha256(entry["output"].encode()).hexdigest()
            records.append(entry)
    return {"seconds": (time.monotonic_ns() - began) / 1e9, "records": records,
            "output_tokens": completion * len(records)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = args.root.resolve()
    traces = json.loads((root / "weka.json").read_text())
    cases = {
        "serial_4096": ([[words(100+i, 4096)] for i in range(1 if args.smoke else 8)], 4),
        "concurrent_4096": ([[words(300+8*i+j, 4096) for j in range(8)]
                             for i in range(6)], 8),
        "weka": ([[session["turns"][i] for session in traces] for i in range(4)], 16),
    }
    results = []
    variants = ["base"] if args.smoke else ["base", "after", "after", "base"]
    for index, variant in enumerate(variants):
        work = root / "output" / f"{'smoke' if args.smoke else 'full'}-{index}"
        source = root / (variant if args.smoke else f"probe-{variant}")
        with served(work, "--source", str(source), "--model", str(root / "checkpoint"),
                    "--tokenizer", str(root / "tokenizer"), "--device", "cuda", "--dtype", "bf16",
                    "--conv-dtype", "bf16", "--page-size", "16", "--max-rows", "8",
                    "--max-context", "4352", "--token-budget", "1024", "--mem-fraction", "0.68",
                    "--set", "state.kv.pages=3400", "--set", "state.gdn.slots=55",
                    "--timeout", "300", ready_s=450) as url, ThreadPoolExecutor(max_workers=8) as pool:
            run_waves(url, pool, [[words(91, 1024)], [words(92, 4096)]], 4)
            if not args.smoke:
                run_waves(url, pool, [[words(500+j, 4096) for j in range(8)]], 16)
            measured = {case: run_waves(url, pool, *bundle) for case, bundle in cases.items()
                        if not args.smoke or case == "serial_4096"}
        if not args.smoke:
            events = read_events(work / "host-a/snapshots/.run")
            for group in measured.values():
                steps = {}
                for row in group["records"]:
                    uid = row["uid"]
                    assert events["recv"][uid][1] == row["prompt_tokens"]
                    first = next(e for e, _, num_tokens, _ in events["deliver"][uid] if num_tokens)
                    plan = events["plan"][uid]
                    row["prefill_steps"] = sum(epoch <= first for epoch, _, _ in plan)
                    row["plan_ms"] = sum(end-start for epoch,start,end in plan if epoch <= first) / 1e6
                    for epoch,start,end in plan:
                        steps[epoch] = (start,end)
                epochs = sorted(steps)
                group["scheduler_ms"] = sum(end-start for start,end in steps.values()) / 1e6
                group["worker_elapsed_ms"] = sum(events["worker_done"][e][0] - events["worker_start"][e][0]
                                                 for e in epochs) / 1e6
                group["worker_idle_median_ms"] = median(
                    max(0, events["worker_start"][b][0] - events["worker_done"][a][0]) / 1e6
                    for a,b in zip(epochs, epochs[1:]))
        results.append({"run": index, "variant": variant, "cases": measured})
        args.output.write_text(json.dumps(results, indent=2) + "\n")
        print(index, variant, {k: (len(group["records"]), round(group["seconds"], 2))
                               for k, group in measured.items()}, flush=True)


if __name__ == "__main__":
    main()
