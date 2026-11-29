"""BF16 GDN projection fusion and FP8 MLP feasibility on the four-layer Qwen shapes."""
import json
from pathlib import Path
from statistics import median
import sys

import torch


def intervals(fn):
    for _ in range(8):
        fn()
    pairs = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
             for _ in range(35)]
    for start, end in pairs:
        start.record()
        fn()
        end.record()
    pairs[-1][1].synchronize()
    return [a.elapsed_time(b) for a, b in pairs]


def quantize(value):
    scale = value.abs().amax().float().clamp(min=1e-8) / 448
    return (value.float() / scale).clamp(-448, 448).to(torch.float8_e4m3fn), scale.reshape(1)


def main(output):
    torch.manual_seed(31)
    torch.set_grad_enabled(False)

    def tensor(*shape):
        return torch.randn(*shape, dtype=torch.bfloat16, device="cuda") * 0.05

    qkvz = tensor(16384, 5120)
    ba = tensor(96, 5120)
    merged = torch.cat((qkvz, ba))
    gate_up = tensor(34816, 5120)
    down = tensor(5120, 17408)
    qgate, sgate = quantize(gate_up)
    qdown, sdown = quantize(down)

    def fp8_mm(value, weight, scale):
        x, sx = quantize(value)
        return torch._scaled_mm(x, weight.t(), sx, scale, out_dtype=torch.bfloat16, use_fast_accum=True)

    result = {}
    for n in (64, 128, 256, 512, 1024, 2048):
        x = tensor(n, 5120)

        def separate():
            return x @ qkvz.t(), x @ ba.t()

        def fused():
            return (x @ merged.t()).split((16384, 96), dim=-1)

        def bf16_mlp():
            gate, up = (x @ gate_up.t()).chunk(2, dim=-1)
            return (torch.nn.functional.silu(gate) * up) @ down.t()

        def fp8_mlp():
            gate, up = fp8_mm(x, qgate, sgate).chunk(2, dim=-1)
            return fp8_mm(torch.nn.functional.silu(gate) * up, qdown, sdown)

        a, b = separate(), fused()
        bf, fp = bf16_mlp(), fp8_mlp()
        samples = {fn.__name__: intervals(fn) for fn in (separate, fused, bf16_mlp, fp8_mlp)}
        result[n] = {"ms": {k: median(v) for k, v in samples.items()}, "raw_ms": samples,
                     "gdn_equal": [torch.equal(u, v) for u, v in zip(a, b, strict=True)],
                     "gdn_max_abs": [(u.float()-v.float()).abs().max().item() for u, v in zip(a, b, strict=True)],
                     "mlp_relative_l2": ((bf.float()-fp.float()).norm()/bf.float().norm()).item()}
        print(n, result[n]["ms"], result[n]["gdn_equal"], result[n]["mlp_relative_l2"], flush=True)
    Path(output).write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main(sys.argv[1])
