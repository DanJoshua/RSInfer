import argparse
import json
import random
import statistics
import subprocess
import time
import urllib.request
from pathlib import Path

from tests.scenarios.deploy import cli, served
from tests.units.support.tokenizer import save_tokenizer
from tests.units.support.worker import tiny_config


def gpu_sample():
    line = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.free,memory.used,temperature.gpu,utilization.gpu",
         "--format=csv,noheader,nounits"], text=True, timeout=5,
    )
    free, used, temp, util = map(int, line.strip().split(","))
    return dict(free_mib=free, used_mib=used, temp_c=temp, util_pct=util)


def check_gpu():
    sample = gpu_sample()
    print("GPU", sample, flush=True)
    if sample["free_mib"] < 6000 or sample["temp_c"] >= 76:
        raise RuntimeError(f"Stopped desktop GPU run at {sample}")
    return sample


def request(url, prompt):
    body = dict(model="Qwen3.8-27B", prompt=prompt, max_tokens=2, temperature=0.0,
                stream=True, ignore_eos=True)
    req = urllib.request.Request(url + "/v1/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    start = time.monotonic_ns()
    ttft = None
    first_event = None
    uid = None
    output = []
    with urllib.request.urlopen(req, timeout=12) as response:
        for line in response:
            if not line.startswith(b"data: "):
                continue
            payload = line[6:].strip()
            if payload == b"[DONE]":
                break
            frame = json.loads(payload)
            if first_event is None:
                first_event = time.monotonic_ns()
                uid = int(frame["id"].split("-")[-1])
            choice = frame["choices"][0]
            if text := choice["text"]:
                if ttft is None:
                    ttft = (time.monotonic_ns() - start) / 1e6
                output.append(text)
    assert ttft is not None, output
    return dict(ttft_ms=ttft, output="".join(output), uid=uid, start=start, first_event=first_event)


def make_model(root):
    config = root / "config"
    config.mkdir(exist_ok=True)
    text = tiny_config(vocab_size=300, max_position_embeddings=1024).to_dict()
    (config / "config.json").write_text(json.dumps(dict(
        architectures=["Qwen3_5ForConditionalGeneration"], model_type="qwen3_5", eos_token_id=0,
        text_config=text)))
    save_tokenizer(root / "tokenizer", 300, eos_in_config=False)
    cli("checkpoint", "--config", str(config), "--out", str(root / "ckpt"),
        "--dtype", "f32", "--device", "cpu", "--seed", "3")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("device", choices=["cpu", "cuda"])
    p.add_argument("mode", choices=["smoke", "ab", "repeat"])
    args = p.parse_args()
    root = args.root
    if not (root / "ckpt" / "config.json").exists():
        make_model(root)

    rng = random.Random(391)
    prompts = {n: [" ".join(f"w{rng.randrange(1, 250)}" for _ in range(n)) for _ in range(8)]
               for n in (128, 512)}
    warmups = {n: [" ".join(f"w{rng.randrange(1, 250)}" for _ in range(n)) for _ in range(2)]
               for n in prompts}
    if args.mode == "repeat":
        workload = [(n, i, prompts[n][i]) for i in range(8) for n in prompts]
    else:
        workload = [(n, i, prompt) for n, batch in prompts.items() for i, prompt in enumerate(batch)]
    variants = ["after"] if args.mode == "smoke" else ["base", "after", "after", "base"]
    results = []
    output_prefix = "probe-" + args.mode
    for index, variant in enumerate(variants):
        if args.device == "cuda":
            before = check_gpu()
        with served(root / f"{args.device}-{output_prefix}-{index}", "--source", str(root / f"probe-{variant}"),
                    "--model", str(root / "ckpt"), "--tokenizer", str(root / "tokenizer"),
                    "--device", args.device, "--dtype", "f32", "--conv-dtype", "f32", "--page-size", "4",
                    "--max-rows", "1", "--max-context", "544", "--token-budget", "512",
                    "--mem-fraction", "0.05", "--cpu-bytes", str(4 << 20), "--timeout", "20",
                    "--set", "state.kv.pages=256", "--set", "state.gdn.slots=8",
                    "--set", "gdn.backend=reference", "--set", "attn.backend=reference", ready_s=45) as url:
            if args.device == "cuda":
                active = check_gpu()
            warm = request(url, "w1 w2 w3 w4")
            print(variant, warm, flush=True)
            results.append(dict(variant=variant, run=index, warmup_tokens=4, **warm))
            if args.mode == "repeat":
                for n, batch in warmups.items():
                    for prompt in batch:
                        records = request(url, prompt)
                        results.append(dict(variant=variant, run=index, warmup_tokens=n, **records))
                        time.sleep(0.12)
            if args.mode != "smoke":
                for offset, (n, i, prompt) in enumerate(workload):
                    if args.device == "cuda" and offset % 4 == 0:
                        check_gpu()
                    records = request(url, prompt)
                    results.append(dict(variant=variant, run=index, tokens=n, request=i, **records))
                    time.sleep(0.12 if args.mode == "repeat" else 0.06)
            if args.device == "cuda":
                end = check_gpu()
        if args.device == "cuda":
            results.append(dict(variant=variant, run=index, before=before, active=active,
                                after_requests=end, after_stop=check_gpu(), warm=warm))
        (root / f"{args.device}-{output_prefix}.json").write_text(json.dumps(results, indent=2))
    if args.mode != "smoke":
        for n in prompts:
            per_variant = {v: [r for r in results if r.get("tokens") == n and r["variant"] == v]
                           for v in ("base", "after")}
            for i in range(len(prompts[n])):
                assert len({r["output"] for rows in per_variant.values() for r in rows if r["request"] == i}) == 1
            print(n, {v: statistics.median(r["ttft_ms"] for r in rows) for v, rows in per_variant.items()})


if __name__ == "__main__":
    main()
