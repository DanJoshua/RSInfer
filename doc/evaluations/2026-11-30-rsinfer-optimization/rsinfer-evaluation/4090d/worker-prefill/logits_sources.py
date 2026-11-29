"""Save the first diverging prefill step's logits outside of performance runs."""
from pathlib import Path
import shutil
import sys

root = Path(sys.argv[1])
for variant in ("base", "after"):
    target = root / f"logits-{variant}"
    shutil.copytree(root / f"mlp-{variant}" / "engine", target / "engine")
    worker = target / "engine/core/worker/unit.py"
    text = worker.read_text()
    anchor = '        print("PROBE sampled", taken.epoch, *sampled.tokens.values(), flush=True)'
    assert text.count(anchor) == 1
    worker.write_text(text.replace(anchor, anchor + """
        if taken.epoch == 112:
            import torch
            torch.save(step.logits.detach().cpu(), "prefill-112.pt")
"""))
