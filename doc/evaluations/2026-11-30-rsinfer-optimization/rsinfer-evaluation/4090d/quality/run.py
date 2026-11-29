"""Score paired public ARC-Challenge and synthetic long-context retrieval tasks."""
import argparse
from collections import Counter
import json
from pathlib import Path
import random
import re
import statistics
import sys

from transformers import AutoTokenizer

OPTIONS = "ABCD"
SEED = 26111558


def cases(arc_path):
    rng = random.Random(SEED)
    arc = sorted(
        (row for row in json.loads(arc_path.read_text())
         if len(row["choices"]["text"]) == 4 and row["answerKey"] in row["choices"]["label"]),
        key=lambda row: row["id"],
    )
    for row in rng.sample(arc, 256):
        choices = "\n".join(f"{label}. {value}" for label, value in
                            zip(OPTIONS, row["choices"]["text"], strict=True))
        answer = OPTIONS[row["choices"]["label"].index(row["answerKey"])]
        yield {"task": "arc", "id": row["id"], "answer": answer,
               "prompt": f"{row['question']}\n{choices}\nReply with just the letter A, B, C, or D."}

    for index in range(64):
        values = rng.sample(range(100000, 999999), 120)
        target = (index * 37) % len(values)
        others = rng.sample([value for i, value in enumerate(values) if i != target], 3)
        choice_values = [values[target], *others]
        rng.shuffle(choice_values)
        records = "\n".join(f"Record R{i:03d}: the access code is {value}." for i, value in enumerate(values))
        choices = "\n".join(f"{label}. {value}" for label, value in zip(OPTIONS, choice_values, strict=True))
        yield {"task": "retrieval", "id": f"record-{index}", "answer": OPTIONS[choice_values.index(values[target])],
               "prompt": f"{records}\nWhat is the access code of record R{target:03d}?\n"
                         f"{choices}\nReply with just the letter A, B, C, or D."}


def choice(text):
    match = re.match(r"(?:[Tt]he answer is\s+)?\(?([A-D])\b", text.lstrip())
    return match[1] if match else None


def run(args):
    sys.path.insert(0, str(args.root))
    from fixed_ab import run_wave
    from tests.scenarios.deploy import served

    model = args.root / "qwen35-2b"
    tok = AutoTokenizer.from_pretrained(model, local_files_only=True)
    all_cases = list(cases(args.arc))
    if args.smoke:
        all_cases = all_cases[:8] + all_cases[-8:]
    for item in all_cases:
        item["input"] = tok.apply_chat_template(
            [{"role": "user", "content": item["prompt"]}], tokenize=False,
            add_generation_prompt=True, enable_thinking=False,
        )
    results = []
    variants = ["base", "after"] if args.smoke else ["base", "after", "after", "base"]
    for run_index, variant in enumerate(variants):
        work = args.root / "output" / f"{args.tag}-{run_index}"
        source = args.root / f"mlp-{variant}"
        rows = []
        with served(work, "--source", str(source), "--model", str(model),
                    "--device", "cuda", "--dtype", "bf16", "--conv-dtype", "bf16",
                    "--page-size", "16", "--max-rows", "8", "--max-context", "4352",
                    "--token-budget", "1024", "--mem-fraction", "0.68", "--set",
                    "state.kv.pages=2048", "--set", "state.gdn.slots=64", "--timeout", "300",
                    ready_s=360) as url:
            # Warm both workload shapes using items excluded from the measured scores.
            for length in (80, 1800):
                warm = [f"Practice request {index}. " + (" green" * length) + "\nReply with A."
                        for index in range(8)]
                run_wave(url, warm, 8, space_tokenizer=False)
            for offset in range(0, len(all_cases), 8):
                wave = all_cases[offset:offset + 8]
                batch = run_wave(url, [item["input"] for item in wave], 8, space_tokenizer=False)
                for item, sample in zip(wave, batch["requests"], strict=True):
                    selected = choice(sample["text"])
                    rows.append({key: item[key] for key in ("task", "id", "answer")} |
                                {"prediction": selected, "correct": selected == item["answer"], **sample,
                                 "wave_seconds": batch["seconds"], "wave": offset // 8})
                if offset % 64 == 0:
                    print(args.tag, run_index, variant, len(rows), flush=True)
        results.append({"variant": variant, "run": run_index, "rows": rows})
        args.output.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n")
        print("finished", run_index, variant,
              Counter((r["task"], r["correct"]) for r in rows), flush=True)


def summarize(path):
    runs = json.loads(path.read_text())
    assert [r["variant"] for r in runs] == ["base", "after", "after", "base"]
    comparisons = {}
    for task in ("arc", "retrieval"):
        paired = [[row for row in r["rows"] if row["task"] == task] for r in runs]
        assert len({tuple((r["id"], r["answer"], r["usage"]["prompt_tokens"], r["usage"]["completion_tokens"])
                          for r in rows) for rows in paired}) == 1
        details = []
        for i, j in [(0, 1), (3, 2)]:
            a, b = paired[i], paired[j]
            deltas = [int(y["correct"]) - int(x["correct"]) for x, y in zip(a, b, strict=True)]
            rng = random.Random(SEED)
            waves = [sum(deltas[i:i + 8]) for i in range(0, len(deltas), 8)]
            assert len(deltas) % 8 == 0
            bootstrap = sorted(sum(rng.choices(waves, k=len(waves))) / len(deltas) * 100
                               for _ in range(10000))
            details.append({
                "runs": [i, j], "n": len(a),
                "base_correct": sum(x["correct"] for x in a), "fp8_correct": sum(x["correct"] for x in b),
                "lost": deltas.count(-1), "gained": deltas.count(1),
                "delta_pp": 100 * sum(deltas) / len(deltas),
                "paired_wave_bootstrap_95_pp": [bootstrap[249], bootstrap[9749]],
                "invalid": [sum(x["prediction"] is None for x in rows) for rows in (a, b)],
                "ttft_p50_ms": [statistics.median(x["ttft_ms"] for x in rows) for rows in (a, b)],
                "output_tok_s": [
                    sum(x["usage"]["completion_tokens"] for x in rows) /
                    sum({x["wave"]: x["wave_seconds"] for x in rows}.values()) for rows in (a, b)
                ],
            })
        comparisons[task] = {"pairs": details, "same_variant_prediction_disagreements": [
            sum(x["prediction"] != y["prediction"] for x, y in zip(paired[i], paired[j], strict=True))
            for i,j in ((0,3), (1,2))
        ]}
    print(json.dumps(comparisons, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("arc", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--tag", default="quality")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--summarize", action="store_true")
    args = parser.parse_args()
    if args.summarize:
        summarize(args.output)
    else:
        run(args)
