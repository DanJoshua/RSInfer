"""A/A and A/B fixed-plan BF16 worker replay for staging correctness.

Compare exact logits, sampled tokens and touched KV/GDN state under identical
plans, including mixed steps, padded buckets, prefix restore and depth-2 decode.
This isolates metadata staging from the different schedules of open-loop runs.
"""
import argparse
import hashlib
import json
from pathlib import Path


def run(root, source, output):
    import random

    import msgspec
    import torch
    from tokenizers import Tokenizer

    from core.contracts.columns import Column, ragged
    from core.contracts.records import StateCopy, StateOps, StateTrack
    from platforms.cuda_graph import CudaGraphPlatform
    from tests.units.support import worker as support
    from run_mixed_qa import load_arc_pool, make_retrieval

    if support.ENGINE.resolve() != (source / "engine").resolve():
        raise ValueError(f"wrong imported engine: {support.ENGINE}, expected {source}")

    class Driver(support.Driver):
        def records(self, chunks, copies=None, fresh_slots=True, track=None):
            delta, plan, ops = super().records(chunks, copies, fresh_slots, track)
            assigns = []
            for assign in ops.assign:
                if assign.kind == "gdn.slots":
                    groups = [[3 * self.requests[int(row)].slot + i for i in range(3)]
                              for row in assign.rows.values()]
                    offsets, ids = ragged("i32", groups)
                    assign = msgspec.structs.replace(assign, offsets=offsets, ids=ids)
                assigns.append(assign)
            prefill = any(self.requests[r].computed < self.requests[r].prompt_len for r in chunks)
            decode = any(self.requests[r].computed >= self.requests[r].prompt_len for r in chunks)
            if prefill and decode:
                plan = msgspec.structs.replace(plan, phase="mixed")
            return delta, plan, StateOps(assigns, ops.copy, ops.track)

    tokenizer = Tokenizer.from_file(str(root / "qwen35-2b/tokenizer.json"))
    arc = load_arc_pool(root / "quality/arc.json", seed=26111558)
    long = tokenizer.encode(make_retrieval(random.Random(19), 19, 100)["prompt"]).ids
    short = [tokenizer.encode(row["prompt"]).ids for row in arc[:4]]
    cfg = json.loads((root / "qwen35-2b/config.json").read_text())
    w = support.Worker(cfg, platform=CudaGraphPlatform(), **{
        "weights.path": str(root / "qwen35-2b"), "model.dtype": "bf16", "state.gdn.conv_dtype": "bf16",
        "state.kv.page_size": 16, "state.kv.pages": 2048, "state.gdn.slots": 64,
        "batch.max_rows": 8, "batch.max_context_len": 6144, "plan.cuda_graph": "required",
        "plan.graph_buckets": [1, 2, 4, 8],
    })
    d = Driver(w, page_size=16)
    records, tracked = [], set()

    def tensor_hash(tensors):
        digest = hashlib.sha256()
        for tensor in tensors:
            value = tensor.detach().contiguous()
            digest.update(str((tuple(value.shape), value.dtype)).encode())
            digest.update(value.view(torch.uint8).cpu().numpy().tobytes())
        return digest.hexdigest()

    def state_hash():
        torch.cuda.synchronize()
        gdn, kv = w.service("state.gdn.slots@1"), w.service("state.kv.paged@1")
        slots = sorted({3 * r.slot + 2 for r in d.requests.values()} | tracked)
        indices = torch.tensor([s + 1 for s in slots], device=gdn.conv.device)
        gdn_hash = tensor_hash([gdn.conv.index_select(1, indices), gdn.temporal.index_select(1, indices)])
        positions = sorted({(r.pages[p // 16] + 1) * 16 + p % 16
                            for r in d.requests.values() for p in range(r.computed)})
        tensors = []
        for layer in sorted(kv.k_buffer):
            buffers = kv.bind(layer).buffers()
            index = torch.tensor(positions, device=buffers["k"].device)
            tensors.extend(buffers[name].index_select(0, index) for name in ("k", "v"))
        return dict(gdn=gdn_hash, kv=tensor_hash(tensors))

    original_records = d.records
    next_plan = {}

    def record_plan(*args, **kwargs):
        delta, plan, ops = original_records(*args, **kwargs)
        next_plan.clear()
        next_plan.update(phase=plan.phase, rows=list(plan.rows.values()),
                         packet_sha256=hashlib.sha256(msgspec.json.encode([delta, plan, ops])).hexdigest())
        return delta, plan, ops

    d.records = record_plan

    def step(chunks, copies=None, track=None):
        result = d.step(chunks, copies, track=track)
        sampled = result.finish()
        records.append(dict(**next_plan, logits=tensor_hash([result.logits]),
                            tokens=list(sampled.tokens.values()), **state_hash()))

    try:
        d.add(0, long)
        d.add(2, short[0])
        d.add(5, short[1])
        tracked.add(0)
        step({0: 512, 2: len(short[0]), 5: len(short[1])}, track=[
            StateTrack("gdn.slots", Column.of("i32", [0]), Column.of("i32", [0]), Column.of("i32", [256]))])
        while d.requests[0].computed < len(long):
            step({0: min(512, len(long) - d.requests[0].computed), 5: 1, 2: 1})
        for rows in ([5, 0, 2], [2], [0, 2, 5]):
            step(dict.fromkeys(rows, 1))
        restored = d.add(7, list(long))
        restored.pages = list(d.requests[0].pages[:16])
        restored.computed = 256
        step({7: 512, 0: 1, 2: 1, 5: 1}, copies=[StateCopy(
            "gdn.slots", "before", Column.of("i32", [0]), Column.of("i32", [3 * restored.slot + 2]))])
        while restored.computed < len(long):
            step({0: 1, 7: min(512, len(long) - restored.computed), 5: 1, 2: 1})
        d.add(4, short[2])
        step({4: len(short[2]), 7: 1, 0: 1, 5: 1, 2: 1})
        for rows in ([4, 7, 0, 5, 2], [7, 0, 2], [2], [2, 4, 5, 7, 0]):
            step(dict.fromkeys(rows, 1))
        pending = []
        for _ in range(12):
            chunks = dict.fromkeys([2, 4, 5, 7, 0], 1)
            delta, plan, ops = d.records(chunks)
            d.epoch += 1
            result = w.service("executor@1").submit(d.epoch, delta, plan, ops)
            slots = []
            for row in chunks:
                request = d.requests[row]
                request.in_batch = request.previous = True
                request.computed += 1
                slots.append((row, len(request.known)))
                request.known.append(-1)
            d.full, d.removed = False, []
            pending.append((result, slots, dict(next_plan)))
            if len(pending) == 2:
                value, targets, packet = pending.pop(0)
                sampled = value.finish()
                tokens = list(sampled.tokens.values())
                for (row, index), token in zip(targets, tokens, strict=True):
                    d.requests[row].known[index] = int(token)
                records.append(dict(**packet, tokens=tokens))
        for value, targets, packet in pending:
            sampled = value.finish()
            tokens = list(sampled.tokens.values())
            for (row, index), token in zip(targets, tokens, strict=True):
                d.requests[row].known[index] = int(token)
            records.append(dict(**packet, tokens=tokens))
        records.append(dict(phase="overlap-drained", logits=tensor_hash([value.logits]), **state_hash()))
        result = dict(source=str(source), probe_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                      steps=records)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(result, indent=2) + "\n")
        print(dict(source=source.name, checked_records=len(records)), flush=True)
    finally:
        w.close()


def compare(paths, output):
    a, repeat, staged = [json.loads(path.read_text()) for path in paths]
    result = dict(baseline_repeatable=a["steps"] == repeat["steps"],
                  staging_identical=a["steps"] == staged["steps"], records=len(a["steps"]),
                  input_sha256={path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in paths})
    result["first_differences"] = [i for i, (x, y) in enumerate(zip(a["steps"], staged["steps"], strict=True)) if x != y]
    output.write_text(json.dumps(result, indent=2) + "\n")
    print(result, flush=True)
    if not result["baseline_repeatable"] or not result["staging_identical"]:
        raise AssertionError("fixed-plan equality was not established; inspect preserved records")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    run_parser = modes.add_parser("run")
    run_parser.add_argument("root", type=Path)
    run_parser.add_argument("source", type=Path)
    run_parser.add_argument("output", type=Path)
    cmp_parser = modes.add_parser("compare")
    cmp_parser.add_argument("records", type=Path, nargs=3)
    cmp_parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.mode == "run":
        run(args.root.resolve(), args.source.resolve(), args.output.resolve())
    else:
        compare(args.records, args.output)


if __name__ == "__main__":
    main()
