"""Direct BF16 Triton causal-convolution experiment on an explicit engine source.

    python bench_conv_blocks.py --source PATH/TO/SyncFree --output kernel.json

Uses the 2B model's prefill input strides, convolution width, channels and state
layout with deterministic synthetic values. An identical dense A/A control and
the compact arm run in balanced, randomly shuffled/reversed triplets. GPU events
measure one eager launch after a queued delay. CPU block-table construction,
correctness checks, warmup, and state restoration are outside that interval.
"""

import argparse
import hashlib
from itertools import accumulate
import json
from pathlib import Path
import platform
import random
from statistics import median
import subprocess
import sys
import time
from unittest.mock import patch


SHAPES = {
    "s1": [3968, 1, 1, 1],
    "s2": [2048, 1, 1, 1],
    "single_long": [3968],
    "equal_long": [992] * 4,
    "balanced_long": [1000, 992, 1000, 992],
    "moderate_skew": [1024, 512, 512, 512],
    "four_to_one": [1024, 256, 256, 256],
    "long_plus_7": [3968] + [1] * 7,
    "long_plus_15": [3968] + [1] * 15,
    "long_plus_31": [3968] + [1] * 31,
    "short_uniform": [1] * 32,
    "boundary_7_8_9": [7, 8, 9, 1, 15, 16, 17],
    "tiny_skew": [32, 1, 1, 1],
}


def distribution(values):
    ordered = sorted(values)
    return {"median": median(values), "p10": ordered[(len(values) - 1) // 10],
            "p90": ordered[(len(values) - 1) * 9 // 10]}


def write_result(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n")
    tmp.replace(path)


def run_shape(torch, conv, name, lengths, dim, projection, width, args):
    tile = conv.CAUSAL_CONV1D_FWD_BLOCK_M
    sizes = [(size + tile - 1) // tile for size in lengths]

    def make_table():
        flat = [x for row, count in enumerate(sizes) for block in range(count) for x in (row, block)]
        return torch.tensor(flat, dtype=torch.int32).view(-1, 2)

    table = make_table().cuda()
    make_table()
    cpu_us = []
    for _ in range(51):
        start = time.perf_counter_ns()
        make_table()
        cpu_us.append((time.perf_counter_ns() - start) / 1000)

    device = torch.device("cuda")
    nrows = len(lengths)
    shape_rng = random.Random(args.seed + list(SHAPES).index(name))
    generator = torch.Generator(device=device).manual_seed(args.seed + list(SHAPES).index(name))

    def random_bf16(shape):
        return torch.randn(shape, device=device, dtype=torch.bfloat16, generator=generator)

    # Match projected_qkvz[:, :qkv_dim].T, with Z left interleaved between input tokens.
    x = random_bf16((sum(lengths), projection))[:, :dim].T
    weight = random_bf16((dim, width))
    original = random_bf16((2 * nrows + 3, dim, width - 1))
    slot_ids = list(range(1, 2 * nrows, 2))
    shape_rng.shuffle(slot_ids)
    untouched = torch.tensor(sorted(set(range(len(original))) - set(slot_ids)), device=device)
    slots = torch.tensor(slot_ids, device=device, dtype=torch.int32)
    has_initial = torch.tensor([row % 2 == 0 for row in range(nrows)], device=device)
    starts = torch.tensor(list(accumulate(lengths, initial=0)), device=device, dtype=torch.int32)
    state = original.clone()

    def launch(arm):
        return conv.causal_conv1d_fn(x, weight, None, state, starts, lengths, cache_indices=slots,
                                     has_initial_state=has_initial, block_table=table if arm == "compact" else None)

    def equal_bits(a, b):
        return torch.equal(a.contiguous().view(torch.int16), b.contiguous().view(torch.int16))

    # Provide the same dense output strides as torch.empty_like() chooses in the real path,
    # with aligned sentinels before and after the output and NaNs in every unwritten element.
    shape = torch.empty_like(x)
    def checked(arm):
        state.copy_(original)
        pad = 256
        backing = torch.full((shape.numel() + 2 * pad,), 91.0, device=device, dtype=x.dtype)
        out = torch.as_strided(backing, shape.shape, shape.stride(), storage_offset=pad)
        out.fill_(float("nan"))
        with patch.object(torch, "empty_like", return_value=out):
            assert launch(arm) is out
        assert torch.isfinite(out).all().item()
        assert (backing[:pad] == 91).all().item() and (backing[-pad:] == 91).all().item()
        assert equal_bits(original[untouched], state[untouched])
        return out, state.clone()

    dense_out, dense_state = checked("dense")
    compact_out, compact_state = checked("compact")
    assert equal_bits(dense_out, compact_out), (name, "output")
    assert equal_bits(dense_state, compact_state), (name, "state")
    del dense_out, dense_state, compact_out, compact_state, shape
    for _ in range(args.warmup):
        launch("dense")
        launch("compact")
    torch.cuda.synchronize()

    timers = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    for timer in timers:
        timer.record()
    torch.cuda.synchronize()
    records = []
    for _ in range(args.pairs):
        order = ["dense", "dense_control", "compact"]
        shape_rng.shuffle(order)
        for actual_order in (order, order[::-1]):
            measured = {}
            for arm in actual_order:
                state.copy_(original)
                # Prime the stream so Python dispatch cannot leave a gap between start and launch.
                torch.cuda._sleep(2_000_000)
                timers[0].record()
                launch(arm)
                timers[1].record()
                timers[1].synchronize()
                measured[arm] = 1000 * timers[0].elapsed_time(timers[1])
            records.append({"order": actual_order, "us": measured})

    times = {arm: distribution([r["us"][arm] for r in records]) for arm in ("dense", "dense_control", "compact")}
    deltas = {arm: distribution([r["us"][arm] - r["us"]["dense"] for r in records])
              for arm in ("dense_control", "compact")}
    grid_y = (dim + 255) // 256
    return {"lengths": lengths, "cta_dense": nrows * max(sizes) * grid_y, "cta_compact": sum(sizes) * grid_y,
            "table_bytes": table.numel() * table.element_size(), "cpu_table_build_us": distribution(cpu_us),
            "input_strides": list(x.stride()), "output_and_state_bitwise_equal": True,
            "untouched_slots": untouched.numel(), "finite_full_output": True, "output_guard_elements_each_end": 256,
            "us": times, "paired_delta_us": deltas, "records": records}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model-config", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20261201)
    parser.add_argument("--pairs", type=int, default=16)
    parser.add_argument("--warmup", type=int, default=12)
    args = parser.parse_args()
    if args.pairs < 1 or args.warmup < 1:
        parser.error("--pairs and --warmup must be positive")
    source = args.source.resolve()
    sys.path.insert(0, str(source / "engine"))
    import torch
    import triton
    from kernels.triton import causal_conv1d as conv
    source_file = Path(conv.__file__).resolve()
    assert source_file == source / "engine/kernels/triton/causal_conv1d.py"
    config = json.loads(args.model_config.read_text())["text_config"]
    key = config["linear_num_key_heads"] * config["linear_key_head_dim"]
    value = config["linear_num_value_heads"] * config["linear_value_head_dim"]
    dim = 2 * key + value
    projection = dim + value
    width = config["linear_conv_kernel_dim"]
    metadata = {"seed": args.seed, "pairs": args.pairs, "warmup_per_arm": args.warmup, "gpu": torch.cuda.get_device_name(),
                "torch": torch.__version__, "triton": triton.__version__, "python": platform.python_version(),
                "driver": subprocess.check_output(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                                                  text=True).strip(), "source": str(source), "conv_channels": dim,
                "projection_channels": projection, "conv_width": width, "layers": config["layer_types"].count("linear_attention"),
                "source_sha256": hashlib.sha256(source_file.read_bytes()).hexdigest(),
                "model_config_sha256": hashlib.sha256(args.model_config.read_bytes()).hexdigest(),
                "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    report = {"metadata": metadata, "complete": False, "shapes": {}}
    for name, lengths in SHAPES.items():
        result = run_shape(torch, conv, name, lengths, dim, projection, width, args)
        report["shapes"][name] = result
        write_result(args.output, report)
        print(f"{name}: {result['us']}, paired delta: {result['paired_delta_us']}", flush=True)
    report["complete"] = True
    write_result(args.output, report)


if __name__ == "__main__":
    main()
