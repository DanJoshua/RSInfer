"""Verify the actual paired server configurations and kernel/graph selection from the run directories."""
import argparse
import hashlib
import json
from pathlib import Path


def source_digest(root):
    files = {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
             for p in (root / "engine").rglob("*")
             if p.is_file() and "__pycache__" not in p.parts and p.suffix != ".pyc"}
    return {"files": len(files), "sha256": hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()}


def audit(directory, source, model, buckets):
    engine = json.loads((directory / "engine.json").read_bytes())
    config = json.loads((directory / "config.json").read_bytes())
    assert Path(engine["source"]).resolve() == source
    assert Path(engine["model"]).resolve() == model
    assert config["sched.overlap"] and config["policy.mixed_chunk"]
    assert config["sched.token_budget"] == 4096 and config["model.dtype"] == "bf16"
    assert config["plan.cuda_graph"] == "required"
    logs = {log.parent.name.rsplit("-", 2)[0]: log.read_text()
            for log in directory.glob("*/snapshots/.run/*/log")}
    assert logs.keys() == {"sched", "frontend", "worker"}
    tracebacks = {role: log.count("Traceback (most recent call last):") for role, log in logs.items()}
    assert not any(tracebacks.values()), tracebacks
    plans = [json.loads(line.split("core.plan: ", 1)[1]) for line in logs["worker"].splitlines()
             if "core.plan: " in line]
    graph = plans[-1]["cuda_graph"]
    assert graph["mode"] == "required" and sorted(graph["buckets"]) == buckets
    assert plans[-1]["prefill"]["layers.gdn@1"]["gdn.chunk_delta_rule@1"] == "triton.gdn.chunk_delta_rule@1"
    assert plans[-1]["prefill"]["layers.attn@1"]["attn.paged_extend@1"] == "flashinfer.attn.paged_extend@1"
    return {"engine": engine, "config": config, "plan": plans[-1],
            "role_tracebacks": tracebacks, "directory": str(directory)}


def main(out):
    qa = json.loads((out / "qa.json").read_bytes())
    poisson = json.loads((out / "poisson-stress12.json").read_bytes())
    sources = {arm: (out / "inputs" / name).resolve()
               for arm, name in (("C4", "after-dirb"), ("SyncFree", "syncfree"))}
    model = (out / "inputs" / "qwen35-2b").resolve()
    results = {"sources": {arm: source_digest(path) for arm, path in sources.items()}}
    order = [(0, "C4"), (0, "SyncFree"), (1, "SyncFree"), (1, "C4")]
    for name, rows in (("qa", qa), ("poisson", poisson["runs"])):
        records = []
        for (round_id, arm), row in zip(order, rows, strict=True):
            assert row["round"] == round_id
            if name == "qa":
                alias = "after-dirb" if arm == "C4" else "syncfree"
                assert row["variant"] == "4096mixed+ov@" + alias
                directory = out / "qa-runs" / f"round-{round_id}-4096mixed+ov_{alias}"
                buckets = [1, 2, 4, 8]
            else:
                assert row["variant"] == arm
                directory = Path(row["run_dir"])
                buckets = [1, 2, 4, 8, 12, 16, 24, 32]
            records.append({"round": round_id, "arm": arm, **audit(directory, sources[arm], model, buckets)})
        configs = [{k: v for k, v in r["config"].items() if k != "frontend.http_port"} for r in records]
        assert all(config == configs[0] for config in configs)
        results[name] = records
    (out / "launches.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    main(p.parse_args().output.resolve())
