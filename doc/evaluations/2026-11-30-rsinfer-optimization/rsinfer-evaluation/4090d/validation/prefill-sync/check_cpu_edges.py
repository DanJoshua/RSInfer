"""Run from the patched xp checkout with its CPU test dependencies installed.

    PYTHONPATH=engine:. OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1 python \
        ../rsinfer-evaluation/4090d/validation/prefill-sync/check_cpu_edges.py

The worker builds a tiny local Qwen3.5 checkpoint with test seed 0.
"""

from __future__ import annotations

from contextlib import closing
from itertools import accumulate
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory

import torch

from core.contracts.columns import Column
from core.contracts.plan import PlanKey
from core.contracts.records import BatchPlan
from kernels.reference import ops as reference
from layers.attn.paged import indptr_of
from tests.units.executors.test_paged_attention import paged, run
from tests.units.executors.test_prefix_track import close, state, track
from tests.units.support.worker import Driver, Worker, hf_model, save_checkpoint, tiny_config

PAGED_SEED = 5418987


def prompt(n: int, seed: int) -> list[int]:
    return [(i * 13 + seed * 7) % 97 for i in range(n)]


def check_tracking(worker: Worker) -> None:
    driver = Driver(worker)
    # Physical slots are allocated in order 0, 1. Submit the lanes in both orders.
    driver.add(6, prompt(111, 3))
    driver.add(2, prompt(110, 5))
    driver.step({2: 10, 6: 17})
    driver.step({6: 84, 2: 90}, track=track([2, 6], [7, 6], [74, 101]))
    end = driver.add(1, prompt(101, 3))
    middle = driver.add(3, prompt(74, 5))
    driver.step({3: 74, 1: 101})
    close(state(worker, 6), state(worker, end.slot))
    close(state(worker, 7), state(worker, middle.slot))
    print("GDN prefix tracking passed for the middle and final snapshots in reordered lanes")


def check_short_tables(worker: Worker) -> None:
    # check_tracking left rows 6 and 2 assigned to physical slots 0 and 1.
    gdn = worker.service("layers.gdn@1")
    batch = worker.service("worker.batch@1")
    count = 0
    for total in range(1, 65):
        width = min(64, max(16, 1 << (total - 1).bit_length()))
        splits = [[total]] + [[n, total - n] for n in range(1, total)]
        for lengths in splits:
            rows = [6, 2][:len(lengths)]
            plan = BatchPlan(Column.of("i32", rows), Column.of("i32", lengths),
                             Column.of("i32", [1, 0][:len(rows)]), Column.of("i64", [0] * total),
                             Column.of("u8", [0] * len(rows)), "prefill", 0)
            gdn.prepare(batch, plan, PlanKey("prefill", 0))
            m = gdn.forward_metadata
            expected = [[lane, chunk] for lane, length in enumerate(lengths)
                        for chunk in range((length + width - 1) // width)]
            assert m.query_start_loc.tolist() == list(accumulate(lengths, initial=0))
            assert m.chunk_offsets.tolist() == list(range(len(lengths) + 1))
            assert m.chunk_indices.tolist() == expected
            assert m.mamba_cache_indices.tolist() == [1, 2][:len(rows)]
            assert m.has_initial_state.tolist() == [True, False][:len(rows)]
            count += 1
    print(f"GDN tables passed for {count} single-row and two-row splits at total lengths 1 through 64")


def check_legacy_paged(worker: Worker) -> None:
    rows = [0, 1, 2]
    want_tokens, want_logits = run(worker, rows, chunk=4)
    paged(worker)
    suffix_calls = 0

    def original(table, indices, lens, indptr, kv_indices, out_cache_loc):
        nonlocal suffix_calls
        if out_cache_loc is None:
            suffix_calls += 1
        reference.create_flashinfer_kv_indices(table, indices, lens, indptr, kv_indices, out_cache_loc)

    worker.service("layers.attn@1").kernels.fns["prefill", "attn.kv_indices@1"] = original
    tokens, logits = run(worker, rows, chunk=4)
    assert suffix_calls and tokens == want_tokens
    for row in rows:
        torch.testing.assert_close(torch.stack(logits[row]), torch.stack(want_logits[row]), rtol=1e-5, atol=1e-5)
    print(f"Legacy six-argument paged kernel passed for {len(rows)} requests with {suffix_calls} extend calls")


def check_paged_layouts() -> None:
    rng = Random(PAGED_SEED)
    cases, pad = 1024, 7
    table = torch.arange(8 * 1028, dtype=torch.int32).flip(0).reshape(8, 1028)
    for _ in range(cases):
        rows = rng.sample(range(8), k=rng.randrange(1, 9))
        lengths = [rng.choice((1, 16, 63, 64, 65, 511, 512, 513, 1023, 1025, rng.randrange(1, 1029)))
                   for _ in rows]
        queries = [rng.randint(1, length) for length in lengths]
        kv = torch.full((sum(lengths) + pad,), -7, dtype=torch.int32)
        out = torch.full((sum(queries) + pad,), -91, dtype=torch.int64)
        reference.create_flashinfer_kv_indices(table, torch.tensor(rows), torch.tensor(lengths),
                                               indptr_of(lengths), kv, out, indptr_of(queries))
        pieces = [table[row, :n] for row, n in zip(rows, lengths, strict=True)]
        assert torch.equal(kv[:-pad], torch.cat(pieces)) and torch.all(kv[-pad:] == -7)
        suffix = torch.cat([piece[-n:] for piece, n in zip(pieces, queries, strict=True)])
        assert torch.equal(out[:-pad], suffix) and torch.all(out[-pad:] == -91)
    print(f"Paged reference passed for {cases} randomized layouts with padded output tails (seed {PAGED_SEED})")


if __name__ == "__main__":
    print(f"PyTorch {torch.__version__}, CPU", flush=True)
    with TemporaryDirectory() as directory:
        cfg = tiny_config()
        weights = save_checkpoint(hf_model(cfg, seed=0), Path(directory))
        with closing(Worker(cfg.to_dict(), **{"weights.path": str(weights), "batch.max_context_len": 192,
                                              "state.kv.pages": 256, "state.gdn.slots": 8})) as worker:
            check_tracking(worker)
            check_short_tables(worker)
            check_legacy_paged(worker)
    check_paged_layouts()
