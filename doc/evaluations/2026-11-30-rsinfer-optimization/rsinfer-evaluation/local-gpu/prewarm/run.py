"""Measure moving the Triton page-assignment first call into worker startup."""
import argparse
import json
from pathlib import Path
import random
import shutil
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from chunked_serving import request
from smoke import gpu_sample
from stages.summarize import read_events
from tests.scenarios.deploy import served

ANCHOR = '        self._expand_pages_on_device = self.tensors["req_to_token"].is_cuda and find_spec("triton") is not None\n'
PROBE = """
        if self._expand_pages_on_device and self.max_rows == 1 and self.max_pages >= 129:
            import time
            started = time.monotonic_ns()
            from kernels.page_assignment import assign_pages

            device = self.tensors["req_to_token"].device
            table = torch.empty((2, self.max_pages * self.page_size), device=device, dtype=torch.int32)
            packet = torch.tensor([1, 0, 0, 129, *range(129)], dtype=torch.int32, device=device)
            assign_pages(table, packet, 1, 129, self.page_size)
            torch.cuda.current_stream(device).synchronize()
            print("PROBE prewarm", 0, time.monotonic_ns() - started, flush=True)
"""


def check_gpu():
    sample = gpu_sample()
    if sample["free_mib"] < 6000 or sample["temp_c"] >= 76:
        raise RuntimeError(f"Stopped GPU run at {sample}")
    return sample


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("model_root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--full-shape", action="store_true")
    args = parser.parse_args()
    args.output.mkdir()
    sources = {name: args.output / name for name in ("base", "prewarm")}
    for folder in sources.values():
        shutil.copytree(args.source / "engine", folder / "engine")
        executor = folder / "engine/executors/pytorch/unit.py"
        code = executor.read_text()
        if '"PROBE batch_apply"' not in code:
            anchor = "        begin = self._mark(device)\n        self.batch.apply(delta, state)\n"
            assert code.count(anchor) == 1
            executor.write_text(code.replace(anchor, anchor +
                '        print("PROBE batch_apply", epoch, time.monotonic_ns(), flush=True)\n'))
    batch = sources["prewarm"] / "engine/worker/batch/unit.py"
    original = batch.read_text()
    assert original.count(ANCHOR) == 1
    batch.write_text(original.replace(ANCHOR, ANCHOR + PROBE))
    rng = random.Random(391)
    length_long = 2048 if args.full_shape else 512
    prompts = [[length, " ".join(f"w{rng.randrange(1, 250)}" for _ in range(length))]
               for length in (4, 128, 128, length_long, length_long)]
    if args.full_shape:
        shape = ["--dtype", "bf16", "--conv-dtype", "bf16", "--page-size", "16", "--max-context", "2304",
                 "--token-budget", "2048", "--mem-fraction", "0.68", "--set", "state.kv.pages=384"]
        checkpoint = "checkpoint"
    else:
        shape = ["--dtype", "f32", "--conv-dtype", "f32", "--page-size", "4", "--max-context", "544",
                 "--token-budget", "512", "--mem-fraction", "0.05", "--set", "state.kv.pages=256",
                 "--set", "gdn.backend=reference", "--set", "attn.backend=reference"]
        checkpoint = "ckpt"
    results = []
    for index, name in enumerate(("base", "prewarm", "prewarm", "base")):
        work = args.output / f"run-{index}"
        gpu = [check_gpu()]
        started = time.monotonic()
        with served(work, "--source", str(sources[name]),
                    "--model", str(args.model_root / checkpoint),
                    "--tokenizer", str(args.model_root / "tokenizer"),
                    "--device", "cuda", "--max-rows", "1", "--timeout", "120",
                    "--set", "state.gdn.slots=8", *shape, ready_s=120) as url:
            ready_s = time.monotonic() - started
            gpu.append(check_gpu())
            rows = [{"input_tokens": n, **request(url, prompt, 2, 120)} for n, prompt in prompts]
            gpu.append(check_gpu())
        gpu.append(check_gpu())
        events = read_events(work / "host-a/snapshots/.run", skip={"page_assign"})
        for row in rows:
            epoch = next(e for e, _, _, chars in events["deliver"][row["uid"]] if chars)
            row["batch_ms"] = (events["batch_apply"][epoch][0] - events["worker_start"][epoch][0]) / 1e6
        warm_ns = events["prewarm"].get(0, (0,))[0]
        results.append(dict(run=index, variant=name, ready_s=ready_s, prewarm_ms=warm_ns / 1e6,
                            rows=rows, gpu=gpu))
        (args.output / "results.json").write_text(json.dumps(results, indent=2) + "\n")
        print(index, name, ready_s, warm_ns / 1e6, [round(r["ttft_ms"], 2) for r in rows], flush=True)
    assert all([r["output"] for r in run["rows"]] == [r["output"] for r in results[0]["rows"]]
               for run in results)


if __name__ == "__main__":
    main()
