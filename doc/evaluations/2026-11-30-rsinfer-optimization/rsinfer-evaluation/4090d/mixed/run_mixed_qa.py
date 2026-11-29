"""Mixed-arrival benchmark with ground-truth ARC-Challenge (short) and long-context retrieval (>4K) prompts."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import random
import re
import time
import urllib.request

from tests.scenarios.deploy import served

OPTIONS = "ABCD"


def load_arc_pool(arc_path: Path, seed: int = 26111558):
    rng = random.Random(seed)
    arc = sorted(
        (row for row in json.loads(arc_path.read_text())
         if len(row["choices"]["text"]) == 4 and row["answerKey"] in row["choices"]["label"]),
        key=lambda row: row["id"],
    )
    out = []
    for row in rng.sample(arc, 96):
        choices = "\n".join(f"{label}. {value}" for label, value in
                            zip(OPTIONS, row["choices"]["text"], strict=True))
        answer = OPTIONS[row["choices"]["label"].index(row["answerKey"])]
        prompt = (f"Question: {row['question']}\n{choices}\n"
                  "First state the final answer as 'Answer: X' (where X is A, B, C, or D), "
                  "then briefly explain your reasoning.\nAnswer:")
        out.append({"id": row["id"], "answer": answer, "prompt": prompt})
    return out


def make_retrieval(rng: random.Random, idx: int, n_records: int):
    values = rng.sample(range(100000, 999999), n_records)
    target = (idx * 37 + 13) % n_records
    others = rng.sample([v for i, v in enumerate(values) if i != target], 3)
    choice_values = [values[target], *others]
    rng.shuffle(choice_values)
    records = "\n".join(f"Record R{i:03d}: the verified access code for terminal {i:03d} is {v}."
                        for i, v in enumerate(values))
    choices = "\n".join(f"{label}. {v}" for label, v in zip(OPTIONS, choice_values, strict=True))
    answer = OPTIONS[choice_values.index(values[target])]
    prompt = (f"{records}\nWhat is the verified access code of Record R{target:03d}?\n"
              f"{choices}\nReply with just the letter A, B, C, or D.\nAnswer:")
    return {"id": f"ret-{idx}-{n_records}", "answer": answer, "prompt": prompt}


def extract_choice(text: str) -> str:
    m = re.search(r"\b([ABCD])\b", text.strip())
    return m.group(1) if m else ""


def build_wave(arc_pool, wave_idx: int):
    rng = random.Random(1000 + wave_idx)
    cases = []
    # 3 short ARC-Challenge requests arriving at t=0, generating 96 tokens
    for j in range(3):
        item = arc_pool[(wave_idx * 3 + j) % len(arc_pool)]
        cases.append(("short", 0.0, item["id"], item["answer"], item["prompt"], 96))
    # 4 long retrieval requests arriving staggered, spanning ~2500 to ~5100 tokens (>4096 included)
    for j, (n_rec, offset) in enumerate([(95, 0.16), (135, 0.26), (195, 0.36), (115, 0.46)]):
        item = make_retrieval(rng, wave_idx * 4 + j, n_rec)
        cases.append(("long", offset, item["id"], item["answer"], item["prompt"], 16))
    return cases


def request(url, case, target):
    kind, offset, cid, answer, prompt, max_tokens = case
    payload = json.dumps({"model": "Qwen3.8-27B", "prompt": prompt, "temperature": 0,
                          "seed": 123, "max_tokens": max_tokens,
                          "ignore_eos": True, "stream": True}).encode()
    req = urllib.request.Request(url + "/v1/completions", data=payload,
                                 headers={"Content-Type": "application/json"})
    time.sleep(max(0, target + offset - time.monotonic()))
    started = time.monotonic()
    times, chunks = [], []
    done = False
    usage = None
    with urllib.request.urlopen(req, timeout=180) as response:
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
    text = "".join(chunks)
    pred = extract_choice(text)
    assert done and usage and usage["completion_tokens"] == max_tokens, usage
    return dict(kind=kind, id=cid, answer=answer, pred=pred, correct=(pred == answer),
                input_tokens=usage["prompt_tokens"], output_tokens=usage["completion_tokens"],
                offset_s=started - target, start=started, end=ended, first=times[0],
                token_times=times, text_sha256=hashlib.sha256(text.encode()).hexdigest())


def wave(url, pool, cases):
    target = time.monotonic() + 0.025
    work = [pool.submit(request, url, case, target) for case in cases]
    return [f.result() for f in work]


def parse_variant(variant: str, default_source: str):
    src = default_source
    base = variant
    if "@" in base:
        base, src = base.split("@", 1)
    overlap = base.endswith("+ov")
    if overlap:
        base = base[:-3]
    mixed = base.endswith("mixed")
    budget = int(base[:-5] if mixed else base)
    return budget, mixed, overlap, src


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
    arc_pool = load_arc_pool(root / "quality/arc.json")
    results = []
    for round_index, order in enumerate(args.orders):
        for variant in order.split(","):
            budget, mixed, overlap, src_name = parse_variant(variant, args.source_dir)
            source = root / src_name
            model = root / "qwen35-2b"
            work = args.output / f"round-{round_index}-{variant.replace('@', '_')}"
            extra = ["--set", f"policy.mixed_chunk={'true' if mixed else 'false'}"]
            if overlap:
                extra.append("--overlap")
            with served(work, "--source", str(source),
                        "--model", str(model), "--device", "cuda", "--dtype", "bf16",
                        "--cuda-graph", args.cuda_graph,
                        "--conv-dtype", "bf16", "--max-rows", "8", "--max-context", "6144",
                        "--page-size", "16", "--token-budget", str(budget),
                        "--set", "state.kv.pages=2048", "--set", "state.gdn.slots=64",
                        *extra,
                        "--mem-fraction", "0.68", "--timeout", "180", ready_s=300) as url:
                with ThreadPoolExecutor(max_workers=8) as pool:
                    for wi in range(args.warmup):
                        wave(url, pool, build_wave(arc_pool, 90 + wi))
                    waves = [wave(url, pool, build_wave(arc_pool, wi)) for wi in range(args.waves)]
            results.append(dict(round=round_index, variant=variant, cuda_graph=args.cuda_graph, waves=waves))
            pending = args.output / "data.json.tmp"
            pending.write_text(json.dumps(results, indent=2) + "\n")
            pending.replace(args.output / "data.json")
            print(round_index, variant, len(waves), flush=True)


if __name__ == "__main__":
    main()
