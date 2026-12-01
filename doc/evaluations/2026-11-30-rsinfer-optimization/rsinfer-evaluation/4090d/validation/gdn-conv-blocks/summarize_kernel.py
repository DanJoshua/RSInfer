"""Recompute first-stage paired CUDA-event summaries from kernel.json using only Python."""

import argparse
import json
import math
import random
from pathlib import Path
from statistics import median


def difference(records, arm):
    return median(r["us"][arm] - r["us"]["dense"] for r in records)


def analyze(raw):
    assert raw["complete"]
    output = {}
    for name, shape in raw["shapes"].items():
        rows = shape["records"]
        assert len(rows) == 2 * raw["metadata"]["pairs"]
        # The runner reverses each random order. Keep these two trials together.
        blocks = list(zip(rows[::2], rows[1::2], strict=True))
        assert all(a["order"] == list(reversed(b["order"])) for a, b in blocks)
        assert shape["output_and_state_bitwise_equal"] and shape["finite_full_output"]
        count = [math.ceil(n / 8) for n in shape["lengths"]]
        channels = math.ceil(raw["metadata"]["conv_channels"] / 256)
        assert (shape["cta_dense"], shape["cta_compact"]) == (
            len(count) * max(count) * channels, sum(count) * channels)
        medians = {arm: median(r["us"][arm] for r in rows) for arm in rows[0]["us"]}
        deltas = {arm: difference(rows, arm) for arm in ("dense_control", "compact")}
        assert all(delta == shape["paired_delta_us"][arm]["median"] for arm, delta in deltas.items())
        rng = random.Random(20261201)
        draws = sorted(difference([r for block in rng.choices(blocks, k=len(blocks)) for r in block], "compact")
                       for _ in range(2000))
        output[name] = {
            "lengths": shape["lengths"],
            "median_us": medians,
            "median_paired_delta_us": deltas,
            "compact_delta_block_bootstrap_95pct_us": [draws[49], draws[1949]],
            "cpu_build_median_us": shape["cpu_table_build_us"]["median"],
        }
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    args = parser.parse_args()
    print(json.dumps(analyze(json.loads(args.raw.read_bytes())), indent=2))
