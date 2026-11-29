"""Generate deterministic BF16 weights for the repository's four-layer Qwen benchmark."""
import json
import sys
from pathlib import Path

from tests.gpu.support import TEXT
from tests.scenarios.deploy import cli
from tests.units.support.tokenizer import save_tokenizer

root = Path(sys.argv[1]).resolve()
config = root / "config"
config.mkdir(exist_ok=True)
(config / "config.json").write_text(json.dumps({
    "architectures": ["Qwen3_5ForConditionalGeneration"],
    "model_type": "qwen3_5",
    "text_config": {**TEXT, "max_position_embeddings": 8192},
}))
save_tokenizer(root / "tokenizer", 248320, eos_in_config=False)
cli("checkpoint", "--config", str(config), "--out", str(root / "checkpoint"),
    "--layers", "4", "--dtype", "bf16", "--device", "cpu", "--seed", "1", timeout=600)
