"""Create an isolated source for CUDA-event prefill profiling."""
from pathlib import Path
import shutil
import sys

source, target = map(Path, sys.argv[1:])
shutil.copytree(source / "engine", target / "engine")


def patch(relative, replacements):
    path = target / "engine" / relative
    text = path.read_text()
    for old, new in replacements:
        assert text.count(old) == 1, old
        text = text.replace(old, new)
    path.write_text(text)


(target / "engine/prefill_probe.py").write_text('''
import json
from contextlib import contextmanager
from contextvars import ContextVar
import torch

current = ContextVar("prefill_ranges", default=None)

@contextmanager
def mark(name):
    ranges = current.get()
    if ranges is None:
        yield
        return
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    begin.record()
    try:
        yield
    finally:
        end.record()
        ranges.append((name, begin, end))

def observe(cls, name, label):
    method = getattr(cls, name)
    def wrapped(self, *args, **kwargs):
        with mark(label):
            return method(self, *args, **kwargs)
    setattr(cls, name, wrapped)

def report(epoch):
    ranges = current.get()
    current.set(None)
    if ranges:
        ranges[-1][2].synchronize()
        print("PREFILL_PROFILE", json.dumps({
            "epoch": epoch,
            "ranges_ms": [[name, begin.elapsed_time(end)] for name, begin, end in ranges],
        }), flush=True)
''')
patch("models/qwen38/unit.py", [
    ("def default_weight_loader(", """from prefill_probe import observe
for method, label in (("linear_attention", "gdn_layer"), ("self_attention", "attention_layer"),
                      ("mlp", "mlp"), ("_logits", "logits")):
    observe(Qwen3_5ForCausalLM, method, label)


def default_weight_loader("""),
    ('        projected_states_qkvz = self.linear.forward(hidden_states, w["linear_attn.in_proj_qkvz.weight"])\n'
     '        projected_states_ba = self.linear.forward(hidden_states, w["linear_attn.in_proj_ba.weight"])',
     '''        from prefill_probe import mark
        with mark("gdn_in_proj"):
            projected_states_qkvz = self.linear.forward(hidden_states, w["linear_attn.in_proj_qkvz.weight"])
            projected_states_ba = self.linear.forward(hidden_states, w["linear_attn.in_proj_ba.weight"])'''),
    ('        core_attn_out, z = self.gdn.forward(\n',
     '        gdn_core = self.gdn.forward\n        from prefill_probe import mark\n        with mark("gdn_core"):\n            core_attn_out, z = gdn_core(\n'),
    ('        attn_output = self.attn.forward(layer_id, q, k, v, num_heads, cfg.num_key_value_heads, head_dim,\n'
     '                                        head_dim ** -0.5)',
     '''        from prefill_probe import mark
        with mark("attention_core"):
            attn_output = self.attn.forward(layer_id, q, k, v, num_heads, cfg.num_key_value_heads, head_dim,
                                            head_dim ** -0.5)'''),
])
patch("executors/pytorch/unit.py", [
    ("        begin = self._mark(device)\n        self.batch.apply(delta, state)\n        try:",
     '''        import prefill_probe
        prefill_probe.current.set([] if device.type == "cuda" and plan.phase != "decode" else None)
        begin = self._mark(device)
        with prefill_probe.mark("batch_apply"):
            self.batch.apply(delta, state)
        try:'''),
    ('        self._copies(state, "before")\n\n        rows_dev_cached:',
     '        self._copies(state, "before")\n\n        rows_dev_cached:'),
    ('                logits = chosen.run(self.batch, plan, input_ids, pos, last_index)',
     '''                import prefill_probe
                with prefill_probe.mark("prepare_and_forward"):
                    logits = chosen.run(self.batch, plan, input_ids, pos, last_index)
                prefill_probe.report(epoch)'''),
])
# The executor's input-construction block runs before backend prepare and forward.
path = target / "engine/executors/pytorch/unit.py"
text = path.read_text()
start = text.index('        # mamba_clear_indices:')
end = text.index('        counts: torch.Tensor | None = None\n', start)
block = text[start:end]
path.write_text(text[:start] + '        import prefill_probe\n        with prefill_probe.mark("input_prepare"):\n' +
                ''.join('    ' + line if line.strip() else line for line in block.splitlines(keepends=True)) + text[end:])
