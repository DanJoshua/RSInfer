"""Supplemental CPU/H2D, length-boundary and high-resolution direct-convolution checks.

Run beside bench_conv_blocks.py with --source, --model-config and --output.
Times one warmed graph replay containing eight copies of the same kernel.
The fixed bank uses identical inputs/outputs for all eight calls. The rotating
banks use distinct input, output and state storage for each call, exceeding L2
for every timed shape. Launch configuration, state restoration and input copies
are outside the graph. Neither timing measures a full model forward.
"""

import argparse
import hashlib
from itertools import accumulate
import json
from pathlib import Path
import random
import sys
import time
from unittest.mock import patch

from bench_conv_blocks import SHAPES, distribution, run_shape, write_result


def ordered_trials(rng, pairs):
    for _ in range(pairs):
        order = ["dense", "dense_control", "compact"]
        rng.shuffle(order)
        yield order
        yield order[::-1]


def summarize(records):
    arms = ("dense", "dense_control", "compact")
    return {arm: distribution([r["us"][arm] for r in records]) for arm in arms}


def graph_timings(torch, conv, lengths, dim, projection, width, tile, args, rotating):
    generator = torch.Generator(device="cuda").manual_seed(args.seed)
    nrows = len(lengths)
    banks = args.group if rotating else 1
    def bf16(shape):
        return torch.randn(shape, device="cuda", dtype=torch.bfloat16, generator=generator)
    weight = bf16((dim, width))
    inputs = [bf16((sum(lengths), projection))[:, :dim].T for _ in range(banks)]
    initial = bf16((nrows * 2 + 3, dim, width - 1))
    states = [initial.clone() for _ in range(banks)]
    outputs = [torch.empty_like(x) for x in inputs]
    starts = torch.tensor(list(accumulate(lengths, initial=0)), dtype=torch.int32, device="cuda")
    slots = torch.tensor([2 * lane + 1 for lane in range(nrows)], device="cuda", dtype=torch.int32)
    active = torch.tensor([lane % 2 == 0 for lane in range(nrows)], device="cuda")
    pairs = [[lane, block] for lane, n in enumerate(lengths) for block in range((n + tile - 1) // tile)]
    table = torch.tensor(pairs, dtype=torch.int32, device="cuda")

    def launch(index, compact):
        with patch.object(torch, "empty_like", return_value=outputs[index]):
            return conv.causal_conv1d_fn(inputs[index], weight, None, states[index], starts, lengths,
                                         cache_indices=slots, has_initial_state=active, block_table=table if compact else None)

    for _ in range(4):
        launch(0, False)
        launch(0, True)
    torch.cuda.synchronize()
    graphs = {}
    for arm in ("dense", "compact"):
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            for i in range(args.group):
                launch(i % banks, arm == "compact")
        graphs[arm] = graph
    graphs["dense_control"] = graphs["dense"]
    for _ in range(args.warmup):
        graphs["dense"].replay()
        graphs["compact"].replay()
    torch.cuda.synchronize()

    start, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    start.record()
    end.record()
    torch.cuda.synchronize()
    records = []
    for order in ordered_trials(random.Random(args.seed), args.pairs):
        times = {}
        for arm in order:
            for state in states:
                state.copy_(initial)
            torch.cuda._sleep(2_000_000)
            start.record()
            graphs[arm].replay()
            end.record()
            end.synchronize()
            times[arm] = 1000 * start.elapsed_time(end) / args.group
        records.append({"order": order, "us": times})
    diffs = {arm: distribution([r["us"][arm] - r["us"]["dense"] for r in records])
             for arm in ("dense_control", "compact")}
    return {"banks": banks, "calls_per_event": args.group,
            "distinct_total_io_storage_bytes": sum(t.untyped_storage().nbytes() for t in inputs + outputs + states),
            "us": summarize(records), "paired_delta_us": diffs, "records": records}


def packed_upload(torch, lengths, tile, args):
    from worker.staging import PinnedUpload
    nrows = len(lengths)
    sizes = [(n + 63) // 64 for n in lengths]
    base = list(accumulate(lengths, initial=0)) + list(range(1, nrows + 1)) + list(accumulate(sizes, initial=0))
    base += [v for lane, count in enumerate(sizes) for block in range(count) for v in (lane, block)]
    def new_table():
        return [v for lane, n in enumerate(lengths) for block in range((n + tile - 1) // tile) for v in (lane, block)]

    packet = {"baseline_packet": base, "with_conv_table": base + new_table(), "standalone_table": new_table()}
    tensors = {arm: torch.tensor(data, dtype=torch.int32) for arm, data in packet.items()}
    uploads = {arm: PinnedUpload() for arm in packet}
    device = torch.device("cuda", 0)
    for _ in range(10):
        for arm in packet:
            uploads[arm].upload(tensors[arm], device)
        torch.cuda.synchronize()
    starts, ends = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    starts.record()
    ends.record()
    torch.cuda.synchronize()
    rng = random.Random(args.seed)
    records = []
    for _ in range(args.pairs):
        order = list(packet)
        rng.shuffle(order)
        for triplet in (order, order[::-1]):
            times = {}
            for arm in triplet:
                src = tensors[arm]
                t0 = time.perf_counter_ns()
                if arm == "baseline_packet":
                    constructed = torch.tensor(base, dtype=torch.int32)
                elif arm == "with_conv_table":
                    constructed = torch.tensor(base + new_table(), dtype=torch.int32)
                else:
                    constructed = torch.tensor(new_table(), dtype=torch.int32)
                build_us = (time.perf_counter_ns() - t0) / 1000
                assert torch.equal(src, constructed)
                torch.cuda._sleep(2_000_000)
                starts.record()
                t0 = time.perf_counter_ns()
                uploaded = uploads[arm].upload(src, device)
                host_us = (time.perf_counter_ns() - t0) / 1000
                ends.record()
                ends.synchronize()
                times[arm] = {"build_us": build_us, "submit_us": host_us, "device_us": 1000 * starts.elapsed_time(ends)}
                assert torch.equal(uploaded.cpu(), src)
            records.append({"order": triplet, "times": times})
    keys = ["build_us", "submit_us", "device_us"]
    summaries = {arm: {k: distribution([r["times"][arm][k] for r in records]) for k in keys} for arm in packet}
    delta = {k: distribution([r["times"]["with_conv_table"][k] - r["times"]["baseline_packet"][k] for r in records])
             for k in keys}
    return {"bytes": {arm: t.numel() * t.element_size() for arm, t in tensors.items()}, "timings": summaries,
            "paired_delta": delta, "records": records}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--model-config", type=Path, required=True)
    p.add_argument("--seed", type=int, default=20261202)
    p.add_argument("--pairs", type=int, default=12)
    p.add_argument("--group", type=int, default=8)
    p.add_argument("--warmup", type=int, default=8)
    args = p.parse_args()
    source = args.source.resolve()
    sys.path.insert(0, str(source / "engine"))
    import torch
    from kernels.triton import causal_conv1d as conv
    assert Path(conv.__file__).resolve() == source / "engine/kernels/triton/causal_conv1d.py"
    cfg = json.loads(args.model_config.read_text())["text_config"]
    vdim = cfg["linear_value_head_dim"] * cfg["linear_num_value_heads"]
    dim = 2 * cfg["linear_key_head_dim"] * cfg["linear_num_key_heads"] + vdim
    width = cfg["linear_conv_kernel_dim"]
    tile = conv.CAUSAL_CONV1D_FWD_BLOCK_M
    report = {"complete": False, "source": str(source), "seed": args.seed, "pairs": args.pairs,
              "torch": torch.__version__, "device": torch.cuda.get_device_name(), "group": args.group,
              "l2_bytes": getattr(torch.cuda.get_device_properties(0), "L2_cache_size", None),
              "warmup_per_arm": args.warmup, "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "primary_script_sha256": hashlib.sha256(Path(__file__).with_name("bench_conv_blocks.py").read_bytes()).hexdigest(),
              "boundaries": {}, "timing": {}, "upload": {}}
    extra = {"total_63": [60, 1, 1, 1], "total_64": [61, 1, 1, 1], "total_65": [62, 1, 1, 1],
             "long_63_64_65": [63, 64, 65, 1], "long_plus_24": [3968] + [1] * 24}
    SHAPES.update(extra)
    for name, lens in extra.items():
        result = run_shape(torch, conv, name, lens, dim, dim + vdim, width, args)
        report["boundaries"][name] = result
        write_result(args.output, report)
        print(name, result["paired_delta_us"], flush=True)
    for name in ("s1", "s2", "long_plus_24", "long_plus_31"):
        lengths = SHAPES[name]
        report["upload"][name] = packed_upload(torch, lengths, tile, args)
        report["timing"][name] = {}
        for mode in ("fixed", "rotating"):
            result = graph_timings(torch, conv, lengths, dim, dim + vdim, width, tile, args, rotating=mode == "rotating")
            report["timing"][name][mode] = result
            write_result(args.output, report)
            print(name, mode, result["paired_delta_us"], flush=True)
    report["complete"] = True
    write_result(args.output, report)


if __name__ == "__main__":
    main()
