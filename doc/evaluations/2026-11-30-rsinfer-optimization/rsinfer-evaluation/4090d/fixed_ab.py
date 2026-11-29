"""Measure Weka waves sent as single ordered IPC records through a localhost HTTP endpoint."""
import argparse
import json
from pathlib import Path
from statistics import median
import time
import urllib.request

from serve_ab import words
from stages.summarize import read_events
from tests.scenarios.deploy import served


def run_wave(url, prompts, output_tokens, *, space_tokenizer=True):
    payload = [{"model": "Qwen3.8-27B", "prompt": prompt, "temperature": 0, "seed": i,
                "max_tokens": output_tokens, "ignore_eos": True, "stream": True}
               for i, prompt in enumerate(prompts)]
    request = urllib.request.Request(url + "/benchmark/fixed-wave",
                                     data=json.dumps(payload).encode(),
                                     headers={"Content-Type": "application/json"})
    rows = {}
    start = time.monotonic_ns()
    with urllib.request.urlopen(request, timeout=300) as response:
        for line in response:
            if not line.startswith(b"data: "):
                continue
            data = line[6:].strip()
            if data == b"[DONE]":
                break
            event = json.loads(data)
            if "error" in event:
                raise RuntimeError(event["error"])
            uid = int(event["id"].rsplit("-", 1)[1])
            row = rows.setdefault(uid, {"uid": uid, "ttft_ms": (time.monotonic_ns()-start)/1e6,
                                        "text": ""})
            row["text"] += event["choices"][0]["text"]
            if usage := event.get("usage"):
                row["usage"] = usage
    elapsed = (time.monotonic_ns()-start)/1e9
    assert len(rows) == len(prompts)
    for row, prompt in zip((rows[uid] for uid in sorted(rows)), prompts, strict=True):
        assert row["usage"]["completion_tokens"] == output_tokens, row
        if space_tokenizer:
            assert row["usage"]["prompt_tokens"] == prompt.count(" ") + 1, row
    return {"seconds": elapsed, "requests": [rows[uid] for uid in sorted(rows)]}


def worker_trace(run):
    for path in (run / "host-a/snapshots/.run").glob("worker-*/log"):
        hashes, tokens = {}, {}
        for line in path.read_text().splitlines():
            if line.startswith("PROBE plan_hash "):
                _, _, epoch, digest = line.split()
                hashes[int(epoch)] = digest
            if line.startswith("PROBE sampled "):
                _, _, epoch, *values = line.split()
                tokens[int(epoch)] = [int(token) for token in values]
        return hashes, tokens
    raise RuntimeError("worker log is missing")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--tag", default="fixed")
    parser.add_argument("--variant", action="append", choices=("base", "after"))
    parser.add_argument("--source-prefix", default="fixed")
    parser.add_argument("--budget", type=int, default=1024)
    args = parser.parse_args()
    root = args.root.resolve()
    traces = json.loads((root / "weka.json").read_text())
    waves = [[entry["turns"][turn] for entry in traces] for turn in range(4)]
    results = []
    for index, variant in enumerate(args.variant or ("base", "after", "after", "base")):
        run = root / "output" / f"{args.tag}-{index}"
        with served(run, "--source", str(root / f"{args.source_prefix}-{variant}"),
                    "--model", str(root / "checkpoint"), "--tokenizer", str(root / "tokenizer"),
                    "--device", "cuda", "--dtype", "bf16", "--conv-dtype", "bf16", "--page-size", "16",
                    "--max-rows", "8", "--max-context", "4352", "--token-budget", str(args.budget),
                    "--mem-fraction", "0.68", "--set", "state.kv.pages=3400", "--set",
                    "state.gdn.slots=55", "--timeout", "300", ready_s=450) as url:
            for length in (1024, 4096):
                run_wave(url, [words(91 + length, length)], 4)
            for i in range(2):
                run_wave(url, [words(500 + 8*i+j, 4096) for j in range(8)], 16)
            measured = [run_wave(url, wave, 16) for wave in waves]
        events = read_events(run / "host-a/snapshots/.run", skip={"plan_hash"})
        hashes, tokens = worker_trace(run)
        for wave in measured:
            steps = {}
            for row in wave["requests"]:
                for epoch, begin, end in events["plan"][row["uid"]]:
                    steps[epoch] = (begin, end)
            wave["steps"] = [
                {"epoch": epoch, "plan_hash": hashes[epoch], "tokens": tokens[epoch],
                 "scheduler_ms": (steps[epoch][1]-steps[epoch][0])/1e6,
                 "worker_ms": (events["worker_done"][epoch][0]-events["worker_start"][epoch][0])/1e6,
                 "device_ms": events["worker_done"][epoch][2]/1000}
                for epoch in sorted(steps)
            ]
        results.append({"run": index, "variant": variant, "waves": measured})
        (root / "output" / f"{args.tag}.json").write_text(json.dumps(results, indent=2) + "\n")
        ttft = [row["ttft_ms"] for wave in measured for row in wave["requests"]]
        print(index, variant, "p50", round(median(ttft), 3), flush=True)


if __name__ == "__main__":
    main()
