"""Replay real trace prefixes through the RSInfer scheduler and a lightweight fixture worker."""

from __future__ import annotations

import argparse
import cProfile
import hashlib
import json
import math
import random
import statistics
from collections import defaultdict
from pathlib import Path
from time import perf_counter_ns, thread_time_ns

from core.sched.loop import Scheduler
from core.ipc.records import encode_record
from core.state.alloc.radix import GDN, KV, RadixLedger, RadixTree
from tests.units.scheduler import support
from tests.units.scheduler.support import bed, request
from tests.units.scheduler.units.schedfix.worker.unit import FixtureWorker, expected

CONTEXT = 8192
CONCURRENCY = 8
MAX_OUTPUT = 8


class ReplayWorker(FixtureWorker):
    # The stock fixture assumes every KV page is request-private. The replay checks
    # scheduling and generated tokens and leaves tensor storage to model-worker tests.
    def _step(self, record):
        self.plan_record_hash.update(encode_record(record))
        super()._step(record)

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.plan_record_hash = hashlib.sha256()

    @staticmethod
    def _write_pages(kind, page, row, position, given, pages):
        pass

    @staticmethod
    def _advance_slot(kind, row, position, count, slots):
        pass


def select_traces(path, session_count):
    sessions = []
    with path.open() as lines:
        for line in lines:
            trace = json.loads(line)
            assert trace["block_size"] == 64
            turns = [
                turn for turn in trace["requests"]
                if turn.get("type") != "subagent" and 128 <= turn["in"] <= CONTEXT
                and len(turn["hash_ids"]) * 64 >= turn["in"]
            ]
            if len(turns) >= 6:
                sessions.append((trace["id"], turns[:8]))
    return random.Random(42).sample(sessions, session_count)


def request_waves(sessions):
    rid = 0
    for start in range(0, len(sessions), CONCURRENCY):
        group = sessions[start:start + CONCURRENCY]
        for turn_idx in range(max(len(turns) for _, turns in group)):
            wave = []
            for session_idx, (_, turns) in enumerate(group, start):
                if turn_idx >= len(turns):
                    continue
                turn = turns[turn_idx]
                # A hash block maps to a unique consecutive run inside its own session.
                prompt = []
                for block in turn["hash_ids"]:
                    first_token = (session_idx << 40) + 64 * block
                    prompt.extend(range(first_token, first_token + 64))
                output = min(MAX_OUTPUT, max(1, turn["out"]))
                rid += 1
                wave.append(request(rid, prompt[:turn["in"]], output))
            yield wave


def distribution(values):
    ordered = sorted(values)
    return {
        "n": len(ordered),
        "sum_ms": sum(ordered) / 1e6,
        "mean_us": statistics.fmean(ordered) / 1000 if ordered else None,
        **{
            f"p{p}_us": ordered[math.ceil(p / 100 * len(ordered)) - 1] / 1000 if ordered else None
            for p in (50, 95, 99)
        },
    }


def run(sessions, pages, slots, profile_path):
    times = defaultdict(list)
    admissions = []
    evictions = []
    prompt_tokens = {}
    scope = None

    def timed(cls, name):
        original = getattr(cls, name)

        def wrapped(self, *args, **kwargs):
            nonlocal scope
            parent = scope
            if cls is RadixLedger:
                scope = args[0], name
            start = thread_time_ns()
            result = original(self, *args, **kwargs)
            elapsed = thread_time_ns() - start
            times[name].append(elapsed)
            if name == "admit" and result is not None:
                admissions.append([args[0], result.prefix, elapsed])
            elif name in ("evict_pages", "evict_states"):
                assert scope is not None
                evictions.append([*scope, name, args[0], len(result[0]), len(result[1]), elapsed])
            scope = parent
            return result

        setattr(cls, name, wrapped)

    timed(Scheduler, "_plan_step")
    timed(Scheduler, "_view")
    timed(Scheduler, "_carry_out")
    for name in ("admit", "reserve", "commit"):
        timed(RadixLedger, name)
    for name in ("evict_pages", "evict_states"):
        timed(RadixTree, name)

    profiler = cProfile.Profile(timer=thread_time_ns, timeunit=1e-9) if profile_path else None
    output_hash = hashlib.sha256()
    plan_token_hash = hashlib.sha256()
    config = {"alloc.radix_cache": True, "batch.max_rows": CONCURRENCY,
              "batch.max_context_len": CONTEXT + MAX_OUTPUT}
    support.FixtureWorker = ReplayWorker
    waves = list(request_waves(sessions))
    with bed(ranks=1, token_budget=1024, max_batch=CONCURRENCY, config=config,
             capacity={KV: pages, GDN: slots}) as replay:
        for wave in waves:
            prompt_tokens.update({req.request: len(req.prompt.values()) for req in wave})
            replay.client.send(wave)
            started = perf_counter_ns()
            if profiler:
                profiler.enable()
            replay.run_until(replay.finished(*(req.request for req in wave)), timeout=30)
            if profiler:
                profiler.disable()
            times["wave_wall"].append(perf_counter_ns() - started)
            for req in wave:
                output = replay.client.outputs[req.request]
                assert output.error is None, output
                assert output.tokens == expected(req.prompt.values(), req.sampling.seed, req.max_tokens), output
                output_hash.update(bytes(output.tokens))
        replay.run_until(replay.idle)
        assert not replay.errors(), replay.errors()
        for _, plan, _ in replay.workers[0].fixture.plans_seen:
            for column in (plan.rows, plan.positions, plan.num_tokens, plan.from_previous, plan.tokens):
                plan_token_hash.update(len(column.data).to_bytes(8, "little"))
                plan_token_hash.update(column.data)
        plan_record_hash = replay.workers[0].fixture.plan_record_hash.hexdigest()

    if profiler:
        profiler.dump_stats(profile_path)
    prefixes = [item[1] for item in admissions]
    assert set(prompt_tokens) == {item[0] for item in admissions}
    return {
        "session_ids": [str(sid) for sid, _ in sessions],
        "settings": {"kv_pages": pages, "gdn_slots": slots, "concurrency": CONCURRENCY,
                     "token_budget": 1024, "context_cap": CONTEXT, "decode_cap": MAX_OUTPUT},
        "requests": len(prompt_tokens),
        "input_tokens": sum(prompt_tokens.values()),
        "prefix_hit_requests": sum(prefix > 0 for prefix in prefixes),
        "cached_tokens": sum(prefixes),
        "page_eviction_requests": len({e[0] for e in evictions if e[2] == "evict_pages"}),
        "state_eviction_requests": len({e[0] for e in evictions if e[2] == "evict_states"}),
        "output_sha256": output_hash.hexdigest(),
        "plan_token_sha256": plan_token_hash.hexdigest(),
        "plan_record_sha256": plan_record_hash,
        "timings": {name: distribution(values) for name, values in times.items()},
        "raw_ns": times,
        "admissions": admissions,
        "evictions": evictions,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--sessions", type=int, default=32)
    parser.add_argument("--pages", type=int, default=18000)
    parser.add_argument("--slots", type=int, default=64)
    parser.add_argument("--profile", type=Path)
    args = parser.parse_args()
    sessions = select_traces(args.trace, args.sessions)
    result = run(sessions, args.pages, args.slots, args.profile)
    args.output.write_text(json.dumps(result, separators=(",", ":")) + "\n")
    summary = {k: v for k, v in result.items() if k not in {"raw_ns", "admissions", "evictions", "session_ids"}}
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
