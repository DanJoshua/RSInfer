"""Replay identical full-weight BF16 worker packets and time depth-two mixed submissions.

run ROOT SOURCE OUTPUT --variant {baseline,candidate} imports the chosen source
in a fresh interpreter. compare BASELINE CANDIDATE OUTPUT needs only Python.
The sync guard and pinned-allocation instrumentation are separate from timings.
"""
import argparse
import contextlib
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys
import time
import traceback
from collections import Counter
from unittest.mock import patch


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n")
    tmp.replace(path)


def digest_tensor(tensor):
    value = tensor.detach().contiguous().cpu()
    digest = hashlib.sha256(value.view(__import__("torch").uint8).numpy().tobytes()).hexdigest()
    return dict(dtype=str(value.dtype), shape=list(value.shape), sha256=digest)


@contextlib.contextmanager
def sync_guard(torch):
    previous = torch.cuda.get_sync_debug_mode()
    try:
        torch.cuda.set_sync_debug_mode("error")
        yield
    finally:
        torch.cuda.set_sync_debug_mode(previous)


@contextlib.contextmanager
def count_allocations(torch):
    counts = Counter()
    original_pin, original_empty = torch.Tensor.pin_memory, torch.empty

    def record(name, frame):
        caller = frame.f_back
        if caller.f_code.co_name == "on_device":
            caller = caller.f_back
        counts[f"{name} {caller.f_globals['__name__']}.{caller.f_code.co_name}"] += 1

    def pin(self, *args, **kw):
        record("pin_memory", sys._getframe())
        return original_pin(self, *args, **kw)

    def empty(*args, **kw):
        if kw.get("pin_memory"):
            record("empty(pin_memory=True)", sys._getframe())
        return original_empty(*args, **kw)

    with patch.object(torch.Tensor, "pin_memory", pin), patch.object(torch, "empty", empty):
        yield counts


def run(args):
    source = args.source.resolve()
    sys.path[:0] = [str(source / "engine"), str(source)]
    import msgspec
    import torch
    from core.contracts.columns import Column
    from platforms.cuda_graph import CudaGraphPlatform
    from tests.units.support.worker import Driver, Worker, ENGINE

    assert ENGINE.resolve() == source / "engine"
    model = args.root.resolve() / "qwen35-2b"
    config = {"weights.path": str(model), "model.dtype": "bf16", "state.gdn.conv_dtype": "bf16",
              "state.kv.page_size": 16, "state.kv.pages": 2048, "state.gdn.slots": 64,
              "batch.max_rows": 8, "batch.max_context_len": 6144, "plan.cuda_graph": "required",
              "plan.graph_buckets": [1, 2, 4, 8]}
    worker = Worker(json.loads((model / "config.json").read_text()), platform=CudaGraphPlatform(), **config)
    executor = worker.service("executor@1")
    epoch = 0

    def driver(lengths, reserve=False):
        d = Driver(worker, page_size=16)
        for row, length in enumerate(lengths):
            req = d.add(row, [1000 + (37 * i + 2627 * row) % 100000 for i in range(length)])
            if reserve:
                pages = math.ceil((length + 8) / 16)
                req.pages = list(range(d.next_page, d.next_page + pages))
                d.next_page += pages
        return d

    def prepare(d, chunks):
        delta, plan, ops = d.records(chunks)
        next_tokens = []
        decoding = []
        for row, n in chunks.items():
            req = d.requests[row]
            decoding.append(req.computed >= req.prompt_len)
            req.computed += n
            req.previous = req.computed >= req.prompt_len
            if req.previous:
                req.known.append(-1)  # A later decode reads its real token via from_previous.
                next_tokens.append(-1)
            else:
                next_tokens.append(req.known[req.computed])
        phase = "decode" if all(decoding) else "mixed" if any(decoding) else "prefill"
        plan = msgspec.structs.replace(plan, phase=phase, next_tokens=Column.of("i64", next_tokens))
        for req in d.requests.values():
            req.in_batch = True
        d.full = False
        return delta, plan, ops

    def submit(packet, guarded=False):
        nonlocal epoch
        epoch += 1
        with sync_guard(torch) if guarded else contextlib.nullcontext():
            step = executor.submit(epoch, *packet)
        assert hasattr(step, "finish"), step
        return step

    def observed(name, packet, step):
        sampled = step.finish()
        logits = step.logits
        assert logits.numel() and torch.isfinite(logits).all().item(), name
        return dict(name=name, packet_sha256=hashlib.sha256(msgspec.json.encode(packet)).hexdigest(),
                    phase=packet[1].phase, counts=list(packet[1].num_tokens.values()),
                    positions=list(packet[1].positions.values()), sample_counts=list(sampled.counts.values()),
                    tokens=list(sampled.tokens.values()), logits=digest_tensor(logits))

    def cases(guarded, allocations=None):
        rows = []
        def release(name, d, counts):
            packet = prepare(d, counts)
            with count_allocations(torch) if allocations is not None else contextlib.nullcontext() as counts_:
                step = submit(packet, guarded)
            if allocations is not None:
                allocations[name] = dict(counts_)
            rows.append(observed(name, packet, step))

        release("single-7", driver([7]), {0: 7})
        for i, n in enumerate((5, 30, 62, 63)):
            d = driver([n, 7, 9])
            release(f"short-setup-{i}", d, {1: 7, 2: 9})
            release(f"mixed-{n}+1+1", d, {0: n, 1: 1, 2: 1})
        d = driver([6033, 7, 9, 13], reserve=True)
        release("chunk-setup", d, {0: 17, 1: 7, 2: 9, 3: 13})
        release("mixed-3968+3", d, {0: 3968, 1: 1, 2: 1, 3: 1})
        release("mixed-2048+3", d, {0: 2048, 1: 1, 2: 1, 3: 1})
        release("decode-after-chunks", d, {0: 1, 1: 1, 2: 1, 3: 1})
        return rows

    def pair(guarded=False):
        d = driver([6033, 7, 9, 13], reserve=True)
        sep = prepare(d, {0: 17, 1: 7, 2: 9, 3: 13})
        submit(sep, guarded).finish()
        first = prepare(d, {0: 3968, 1: 1, 2: 1, 3: 1})
        second = prepare(d, {0: 2048, 1: 1, 2: 1, 3: 1})
        begin = time.perf_counter_ns()
        a = submit(first, guarded)
        after_a = time.perf_counter_ns()
        b = submit(second, guarded)
        after_b = time.perf_counter_ns()
        a_ready = a.ready()
        a.finish()
        first_return = time.perf_counter_ns()
        b.finish()
        end = time.perf_counter_ns()
        return dict(s1_submit_ms=(after_a-begin)/1e6, s2_submit_ms=(after_b-after_a)/1e6,
                    s1_sample_available_ms=(first_return-begin)/1e6, pair_done_ms=(end-begin)/1e6,
                    s1_device_ms=a.stats().device_us/1000, s2_device_ms=b.stats().device_us/1000,
                    s1_ready_after_s2_submit=a_ready), (first, second), (a, b)

    output = dict(source=str(source), variant=args.variant, config=config, gpu=torch.cuda.get_device_name(),
                  pytorch=torch.__version__, script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    try:
        resolved = worker.service("plan@1").resolved
        assert resolved["prefill"]["layers.gdn@1"]["gdn.chunk_delta_rule@1"] == "triton.gdn.chunk_delta_rule@1"
        output["resolved"] = {k: resolved[k] for k in ("prefill", "graph")}
        cases(False)  # compile all measured shapes before enabling the sync guard
        counts = {}
        output["records"] = cases(False, counts)
        output["pinned_allocations_warm_submit"] = counts
        pair()
        output["pairs"] = [pair()[0] for _ in range(args.pairs)]
        _, packets, steps = pair()
        output["overlap"] = [observed(f"overlap-{i}", p, s)
                             for i, (p, s) in enumerate(zip(packets, steps, strict=True))]
        write(args.output, output)
        try:
            checked = cases(True)
            _, packets, steps = pair(True)
            overlaps = [observed(f"overlap-{i}", p, s) for i, (p, s) in enumerate(zip(packets, steps, strict=True))]
            assert checked == output["records"] and overlaps == output["overlap"]
            output["sync_debug"] = dict(passed=True, guarded_submits=len(checked) + 3)
        except RuntimeError as exc:
            output["sync_debug"] = dict(passed=False, error=str(exc), traceback=traceback.format_exc())
        write(args.output, output)
        if args.variant == "candidate":
            assert output["sync_debug"]["passed"], output["sync_debug"]
        else:
            assert not output["sync_debug"]["passed"] and "synchroniz" in output["sync_debug"]["error"].lower(), output["sync_debug"]
    finally:
        worker.close()


def compare(args):
    base, candidate = (json.loads(p.read_bytes()) for p in (args.baseline, args.candidate))
    identical = {k: base[k] == candidate[k] for k in ("records", "overlap", "script_sha256", "config")}
    checks = {**identical, "baseline_sync_detected": not base["sync_debug"]["passed"],
              "candidate_guard_passed": candidate["sync_debug"]["passed"]}
    metrics = {}
    for key in ("s1_submit_ms", "s2_submit_ms", "s1_sample_available_ms", "s1_device_ms", "s2_device_ms", "pair_done_ms"):
        metrics[key] = {}
        for raw in (base, candidate):
            values = sorted(row[key] for row in raw["pairs"])
            metrics[key][raw["variant"]] = dict(n=len(values), median=statistics.median(values),
                                                p95=values[math.ceil(0.95 * len(values)) - 1], max=values[-1])
    data = dict(checks=checks, metrics=metrics, input_sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                                                           for p in (args.baseline, args.candidate)})
    write(args.output, data)
    print(json.dumps(data, indent=2))
    return 0 if all(checks.values()) else 1


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="mode", required=True)
    r = sub.add_parser("run")
    for name in ("root", "source", "output"):
        r.add_argument(name, type=Path)
    r.add_argument("--variant", choices=["baseline", "candidate"], required=True)
    r.add_argument("--pairs", type=int, default=12)
    c = sub.add_parser("compare")
    for name in ("baseline", "candidate", "output"):
        c.add_argument(name, type=Path)
    args = cli.parse_args()
    raise SystemExit(run(args) if args.mode == "run" else compare(args))
