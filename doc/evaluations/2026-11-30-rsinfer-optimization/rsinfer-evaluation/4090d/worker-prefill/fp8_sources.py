"""Build an isolated FP8 MLP prefill candidate from the fixed-wave service source."""
from pathlib import Path
import shutil
import sys

source, target = map(Path, sys.argv[1:])
shutil.copytree(source / "engine", target / "engine")
(target / "engine/prefill_fp8.py").write_text('''
from contextvars import ContextVar

enabled = ContextVar("prefill_fp8_enabled", default=False)
''')
executor = target / "engine/executors/pytorch/unit.py"
code = executor.read_text()
old = "                logits = chosen.run(self.batch, plan, input_ids, pos, last_index)"
assert code.count(old) == 1
executor.write_text(code.replace(old, """                from prefill_fp8 import enabled
                flag = enabled.set(device.type == "cuda" and plan.phase == "prefill")
                try:
                    logits = chosen.run(self.batch, plan, input_ids, pos, last_index)
                finally:
                    enabled.reset(flag)"""))

model = target / "engine/models/qwen38/unit.py"
code = model.read_text()
old = '        self._cached: tuple[int, list[Mapping[str, torch.Tensor]]] = (-1, [])'
assert code.count(old) == 1
code = code.replace(old, old + """
        self._fp8_mlp_weights: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
""".rstrip())
old = '        gate_up = self.linear.forward(x, w["mlp.gate_up_proj.weight"])'
assert code.count(old) == 1
code = code.replace(old, '''        from prefill_fp8 import enabled
        if enabled.get() and x.dtype == torch.bfloat16:
            gate_up = self._fp8_linear(x, w["mlp.gate_up_proj.weight"])
            return self._fp8_linear(self.act.silu_and_mul(gate_up), w["mlp.down_proj.weight"])
''' + old)
old = "    def self_attention(self, layer_id:"
assert code.count(old) == 1
code = code.replace(old, '''    def _fp8_linear(self, x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        key = weight.data_ptr()
        packed = self._fp8_mlp_weights.get(key)
        if packed is None:
            packed = self._fp8_quantize(weight)
            self._fp8_mlp_weights[key] = packed
        qw, sw = packed
        qx, sx = self._fp8_quantize(x)
        return torch._scaled_mm(qx, qw.t(), sx, sw, out_dtype=torch.bfloat16, use_fast_accum=True)

    @staticmethod
    def _fp8_quantize(value: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        scale = value.abs().amax().float().clamp(min=1e-8) / 448
        quantized = (value.float() / scale).clamp(-448, 448).to(torch.float8_e4m3fn)
        return quantized, scale.reshape(1)

''' + old)
model.write_text(code)
