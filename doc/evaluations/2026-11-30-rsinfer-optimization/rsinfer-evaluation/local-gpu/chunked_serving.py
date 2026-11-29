"""Bounded desktop GPU A/B for chunked prefill and concurrent long/short traffic."""

import argparse
import json
import random
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from smoke import check_gpu
from stages.summarize import read_events
from tests.scenarios.deploy import served


def request(url, prompt, output_tokens, timeout=15):
    data = json.dumps(dict(model="Qwen3.8-27B", prompt=prompt, max_tokens=output_tokens,
                           temperature=0, ignore_eos=True, stream=True)).encode()
    req = urllib.request.Request(url + "/v1/completions", data,
                                 {"Content-Type": "application/json"})
    start = time.monotonic_ns()
    first = uid = None
    chunks = []
    done = False
    with urllib.request.urlopen(req, timeout=timeout) as response:
        for line in response:
            if not line.startswith(b"data: "):
                continue
            payload = line[6:].strip()
            if payload == b"[DONE]":
                done = True
                break
            frame = json.loads(payload)
            if "error" in frame:
                raise RuntimeError(frame["error"])
            uid = int(frame["id"].rsplit("-", 1)[1])
            if piece := frame["choices"][0]["text"]:
                if first is None:
                    first = time.monotonic_ns()
                chunks.append(piece)
    end = time.monotonic_ns()
    assert done and first is not None and uid is not None
    return dict(uid=uid, start_ns=start, end_ns=end, ttft_ms=(first - start) / 1e6,
                output="".join(chunks))


def prompt(seed, length):
    rng = random.Random(seed)
    return " ".join(f"w{rng.randrange(1, 250)}" for _ in range(length))


def add_timings(records, events):
    for record in records:
        uid = record["uid"]
        assert events["recv"][uid][1] == record["input_tokens"]
        first_epoch = next(epoch for epoch, _, _, chars in events["deliver"][uid] if chars)
        plans = [(epoch, start, end) for epoch, start, end in events["plan"][uid]
                 if epoch <= first_epoch]
        record["steps_until_first_text"] = len(plans)
        record["plan_ms"] = sum(end - start for _, start, end in plans) / 1e6
        record["worker_ms"] = sum(events["worker_done"][epoch][0] - events["worker_start"][epoch][0]
                                  for epoch, _, _ in plans) / 1e6


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sandbox", type=Path, help="Local GPU sandbox with checkpoint and stage probe sources")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = []
    for index, variant in enumerate(("base", "after", "after", "base")):
        gpu = [check_gpu()]
        work = args.sandbox / f"cuda-chunked-{index}"
        rows = []
        with served(work, "--source", str(args.sandbox / f"probe-{variant}"),
                    "--model", str(args.sandbox / "ckpt"), "--tokenizer", str(args.sandbox / "tokenizer"),
                    "--device", "cuda", "--dtype", "f32", "--conv-dtype", "f32", "--page-size", "4",
                    "--max-rows", "3", "--max-context", "944", "--token-budget", "256",
                    "--mem-fraction", "0.05", "--timeout", "20", "--set", "state.kv.pages=640",
                    "--set", "state.gdn.slots=24", "--set", "gdn.backend=reference",
                    "--set", "attn.backend=reference", ready_s=45) as url:
            gpu.append(check_gpu())
            for i, length in enumerate((4, 128, 256, 896, 896)):
                sample = request(url, prompt(51 + i, length), 2)
                rows.append(dict(case="warmup", wave=i, input_tokens=length, **sample))
            for wave in range(6):
                gpu.append(check_gpu())
                sample = request(url, prompt(100 + wave, 896), 2)
                rows.append(dict(case="chunked", wave=wave, input_tokens=896, **sample))
                time.sleep(0.12)
            with ThreadPoolExecutor(max_workers=3) as pool:
                for wave in range(5):
                    gpu.append(check_gpu())
                    # Launch the long request first, then issue two short requests while it is in flight.
                    long_sent = threading.Event()

                    def send(length, seed, output_tokens):
                        if length == 896:
                            long_sent.set()
                        else:
                            assert long_sent.wait(5)
                            time.sleep(0.012)
                        return request(url, prompt(seed, length), output_tokens)

                    cases = ((896, 20), (64, 12), (96, 12))
                    futures = [pool.submit(send, length, 200 + 3 * wave + i, output_tokens)
                               for i, (length, output_tokens) in enumerate(cases)]
                    for (length, _), future in zip(cases, futures, strict=True):
                        rows.append(dict(case="concurrent", wave=wave, input_tokens=length, **future.result()))
                    time.sleep(0.15)
            gpu.append(check_gpu())
        gpu.append(check_gpu())
        add_timings(rows, read_events(work / "host-a/snapshots/.run"))
        assert all(r["steps_until_first_text"] == 4 for r in rows if r["case"] == "chunked")
        result.append(dict(run=index, variant=variant, gpu=gpu, requests=rows))
        args.output.write_text(json.dumps(result, indent=2) + "\n")
        print(variant, index, len(rows), "requests", flush=True)


if __name__ == "__main__":
    main()
