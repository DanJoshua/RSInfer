"""Verify mixed/radix multi-turn replay and live config through the deployed HTTP service."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from tests.scenarios.deploy import CLI, ENV, served


def instrument(source, dest):
    # Snapshot only. Emit what the scheduler actually sealed, joined to HTTP completion IDs.
    shutil.copytree(source / "engine", dest / "engine", ignore=shutil.ignore_patterns("__pycache__"))
    path = dest / "engine/core/sched/loop.py"
    mark = '        counts = [1 if row in step.speculative else n for row, n in step.counts.items()]'
    code = path.read_text()
    if code.count(mark) != 1:
        raise RuntimeError(f"cannot locate BatchPlan construction in {path}")
    probe = '''        for request in step.admitted:
            print("MECH_ADMIT", request.input.request, request.computed, file=sys.stderr, flush=True)
        if phase == "mixed":
            tracked = {r for r, _, _ in step.track.get("gdn.slots", [])}
            decodes = [row for row in step.rows if row not in step.prefill_rows]
            print("MECH_MIXED", step.epoch, ",".join(map(str, step.rows.values())),
                  len(tracked.intersection(decodes)), file=sys.stderr, flush=True)
'''
    path.write_text(code.replace(mark, probe + mark))


def stream(url, case, first_event=None):
    body = dict(model="Qwen3.8-27B", prompt=case["prompt"], max_tokens=case["output"],
                temperature=0, seed=123, ignore_eos=True, stream=True)
    row = {k: v for k, v in case.items() if k != "prompt"}
    row["prompt_sha256"] = hashlib.sha256(case["prompt"].encode()).hexdigest()
    req = urllib.request.Request(url + "/v1/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    times, pieces = [], []
    row["start_s"] = time.monotonic()
    done = False
    try:
        with urllib.request.urlopen(req, timeout=180) as response:
            row["status"] = response.status
            for line in response:
                if not line.startswith(b"data: "):
                    continue
                data = line[6:].strip()
                if data == b"[DONE]":
                    done = True
                    break
                event = json.loads(data)
                if "error" in event:
                    raise RuntimeError(event["error"])
                choice = event["choices"][0]
                row["uid"] = int(event["id"].removeprefix("cmpl-"))
                times.append(time.monotonic())
                pieces.append(choice["text"])
                if first_event is not None:
                    first_event.set()
                if "usage" in event:
                    row.update(usage=event["usage"], identities=event["engine_identities"],
                               finish_reason=choice["finish_reason"])
        if not done or row.get("usage", {}).get("completion_tokens") != case["output"]:
            raise ValueError("incomplete SSE stream or wrong token count")
    except urllib.error.HTTPError as exc:
        row.update(status=exc.code, error=exc.read().decode())
    except Exception as exc:
        row.update(error=f"{type(exc).__name__}: {exc}")
    row["end_s"] = time.monotonic()
    row["events_s"] = times
    text = "".join(pieces)
    row["response"] = text
    if times:
        row["ttft_ms"] = (times[0] - row["start_s"]) * 1000
        row["max_pause_ms"] = max((1000 * (b - a) for a, b in zip(times, times[1:])), default=0)
    if "gold" in case:
        choice = re.search(r"\b([ABCD])\b", text)
        row["pred"] = choice.group(1) if choice else ""
        row["correct"] = row["pred"] == case["gold"]
    return row


def control(run, *args):
    started = time.monotonic()
    result = subprocess.run([sys.executable, str(CLI), "control", *args, "--run", str(run)],
                            env=ENV, capture_output=True, text=True, timeout=90)
    return dict(start_s=started, end_s=time.monotonic(), rc=result.returncode,
                reply=json.loads(result.stdout) if result.stdout.strip() else None, stderr=result.stderr)


def pid_map(run):
    reply = control(run, "status")
    if reply["rc"] or not reply["reply"]:
        raise RuntimeError(reply)
    return {p["proc"]: p["local_pid"] for p in reply["reply"]["procs"]}


def plan_records(run):
    rows = []
    for path in sorted(run.glob("*/snapshots/.run/worker-*/log")):
        for line in path.read_text().splitlines():
            if line.startswith("core.plan: {"):
                rows.append(json.loads(line.removeprefix("core.plan: "))["cuda_graph"])
    return rows


def traces(run):
    path, = run.glob("*/snapshots/.run/sched-*/log")
    admissions, mixed = {}, []
    for line in path.read_text().splitlines():
        if line.startswith("MECH_ADMIT "):
            _, uid, hit = line.split()
            admissions[int(uid)] = int(hit)
        if line.startswith("MECH_MIXED "):
            _, epoch, uids, tracked = line.split()
            mixed.append({"epoch": int(epoch), "uids": list(map(int, uids.split(","))),
                          "tracked_decode_rows": int(tracked)})
    return admissions, mixed


def cases(qa, arc, wave):
    return [dict(id=cid, kind=kind, gold=answer, prompt=prompt, output=n, delay=delay)
            for kind, delay, cid, answer, prompt, n in qa.build_wave(arc, wave)]


def wave(url, cases_, pool):
    start = time.monotonic()
    def at(case):
        time.sleep(max(0, start + case["delay"] - time.monotonic()))
        return stream(url, case)
    jobs = [pool.submit(at, case) for case in cases_]
    return [j.result() for j in jobs]


def dialogues(tokenizer):
    groups = []
    for group in range(4):
        # Distinct initial tokens between groups and canonical previous answers across variants.
        prompt = f"Notebook {group}. Use the following register to answer questions.\n"
        count = 0
        while len(tokenizer.encode(prompt)) < 2090 + 280 * group:
            prompt += f"Entry {count}: station {group} marks this sample as reviewed and archived.\n"
            count += 1
        prefix_tokens = len(tokenizer.encode(prompt))
        assert 2048 <= prefix_tokens <= 3072, prefix_tokens
        turns = []
        for turn in range(3):
            before = len(tokenizer.encode(prompt))
            for i in range(13 + 4 * turn):
                prompt += f"Update {turn}-{i}: collection {group} archived sample {i} after review.\n"
            answer = "ABCD"[(group + turn) % 4]
            prompt += (f"The verification label for this update is {answer}.\nUser: What is the verification "
                       "label for this update? Reply with just A, B, C, or D.\nAssistant:")
            ntokens = len(tokenizer.encode(prompt))
            added = ntokens - before
            assert 128 <= added <= 512, added
            turns.append(dict(id=f"g{group}-t{turn}", group=group, turn=turn, kind="dialogue",
                              prompt=prompt, output=16, gold=answer, prefix_tokens=prefix_tokens,
                              input_tokens=ntokens, appended_tokens=added))
            prompt += f" {answer}\n"
        groups.append(turns)
    return groups


def radix_work(url, groups, arc, pool):
    rows = []
    for turn in range(3):
        short = [dict(id=f"arc-{turn}-{j}", kind="short", prompt=item["prompt"], gold=item["answer"],
                      output=96, delay=0) for j, item in enumerate(arc[turn * 3:turn * 3 + 3])]
        long = [dict(turns[turn], delay=.13 + .06 * g) for g, turns in enumerate(groups)]
        rows.extend(wave(url, short + long, pool))
    return rows


def live_switch(url, run, target, pool, anchor_tokens=1024, probe_count=None):
    first = threading.Event()
    anchor = pool.submit(stream, url, dict(id="anchor", kind="anchor", output=anchor_tokens,
                                           prompt="List the positive integers one at a time."), first)
    if not first.wait(30):
        raise RuntimeError(f"anchor stream failed to start: {anchor.result()}")
    job = pool.submit(control, run, "apply", "--config", json.dumps({"policy.mixed_chunk": target}))
    probes = []
    while (not job.done() if probe_count is None else len(probes) < probe_count):
        probes.append(pool.submit(stream, url, dict(id=f"probe-{len(probes)}", kind="probe", output=4,
                                                    prompt=f"Say hello to visitor {len(probes)}.")))
        time.sleep(.025)
    cmd, row = job.result(), anchor.result()
    probe_rows = [p.result() for p in probes]
    reply = cmd["reply"] or {}
    plans = reply.get("processes", {}).values()
    checks = dict(committed=cmd["rc"] == 0 and reply.get("status") == "committed",
                  requested_config_in_plan=any(p.get("config", {}).get("policy.mixed_chunk") is target for p in plans),
                  under_one_second=cmd["end_s"] - cmd["start_s"] <= 1,
                  no_drain_or_restart=not any(any(k in p for k in ("drain", "restart", "reload", "actions"))
                                               for p in plans) and not reply.get("restarted"),
                  single_stream_crossed_both_identities=(not row.get("error") and len(row.get("identities", [])) >= 2
                                                        and row["events_s"][0] < cmd["start_s"] < cmd["end_s"]
                                                        < row["events_s"][-1]),
                  probes_complete=any(cmd["start_s"] <= p["start_s"] < cmd["end_s"] for p in probe_rows)
                                  and all(not p.get("error") for p in probe_rows))
    return dict(target=target, command=cmd, anchor=row, probes=probe_rows, checks=checks)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--source", default="after-dirb")
    parser.add_argument("--worker-only", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    root, out = args.root.resolve(), args.output.resolve()
    source, model = root / args.source, root / "qwen35-2b"
    if args.worker_only:
        check = worker_checkpoint(model)
        (out / "mixed-worker-state.json").write_text(json.dumps(check, indent=2) + "\n")
        return
    sys.path.extend([str(Path(__file__).resolve().parents[1] / "mixed"), str(root), str(root / "mixed")])
    import run_mixed_qa as qa
    from transformers import AutoTokenizer
    groups = dialogues(AutoTokenizer.from_pretrained(model, local_files_only=True))
    arc = qa.load_arc_pool(root / "quality/arc.json")
    out.mkdir(parents=True, exist_ok=True)
    rows = {}
    live = {}
    for name, radix, mixed in [("radix-off-mixed-on", False, True), ("radix-on-mixed-on", True, True),
                               ("radix-on-mixed-off", True, False)]:
        run = out / name
        # Use independent initial caches and freshly materialized run directories.
        if run.exists():
            raise ValueError(f"run directory already exists: {run}")
        with tempfile.TemporaryDirectory(prefix="mechanisms-", dir=out) as tmp:
            staged = Path(tmp)
            instrument(source, staged)
            args_ = ["--source", str(staged), "--model", str(model), "--device", "cuda",
                     "--dtype", "bf16", "--conv-dtype", "bf16", "--cuda-graph", "required",
                     "--max-rows", "8", "--max-context", "6144", "--token-budget", "4096", "--overlap",
                     "--page-size", "16", "--set", "state.kv.pages=2048", "--set", "state.gdn.slots=96",
                     "--set", f"policy.mixed_chunk={json.dumps(mixed)}", "--mem-fraction", "0.68",
                     "--timeout", "180", *([] if radix else ["--disable-radix-cache"])]
            with served(run, *args_, ready_s=360) as url, ThreadPoolExecutor(max_workers=12) as pool:
                wave(url, cases(qa, arc, 91), pool)
                records = radix_work(url, groups, arc, pool)
                admissions, mixed_steps = traces(run)
                for row in records:
                    if not row.get("error"):
                        row["cached_tokens"] = admissions[row["uid"]]
                        if row["kind"] == "dialogue":
                            assert row["input_tokens"] == row["usage"]["prompt_tokens"]
                relevant = {r["uid"] for r in records if "uid" in r}
                rows[name] = dict(records=records, mixed_steps=[s for s in mixed_steps if relevant.intersection(s["uids"])])
                if name == "radix-on-mixed-off":
                    live["pids_before"] = pid_map(run)
                    live["graph_before"] = plan_records(run)
                    live["waves"] = []
                    live["switches"] = []
                    for phase, setting in enumerate((False, True, False)):
                        if phase:
                            live["switches"].append(live_switch(url, run, setting, pool))
                        # Disjoint cold retrieval prompts in each phase (the same length pattern).
                        records_ = wave(url, cases(qa, arc, 72 + phase), pool)
                        _, steps = traces(run)
                        ids = {r["uid"] for r in records_ if "uid" in r}
                        live["waves"].append(dict(setting=setting, records=records_,
                                                  mixed_steps=[s for s in steps if ids.intersection(s["uids"])]))
                    live["idle_controls"] = []
                    for setting in (True, False):
                        cmd = control(run, "apply", "--config", json.dumps({"policy.mixed_chunk": setting}))
                        live["idle_controls"].append(dict(setting=setting, command=cmd))
                    live["pids_after"] = pid_map(run)
                    live["graph_after"] = plan_records(run)
        (out / "mechanisms-raw.json").write_text(json.dumps({"radix": rows, "live": live}, indent=2) + "\n")
        print(name, "complete", flush=True)
    result = summarize(rows, live)
    (out / "mechanisms-summary.json").write_text(json.dumps(result, indent=2) + "\n")
    subprocess.run([sys.executable, str(Path(__file__).resolve()), str(root), str(out), "--worker-only",
                    "--source", args.source], cwd=source,
                   env={**os.environ, "PYTHONPATH": f"{source / 'engine'}:{source}"}, check=True)
    result["mixed_worker_state"] = json.loads((out / "mixed-worker-state.json").read_text())
    (out / "mechanisms-summary.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


def summarize(rows, live):
    radix = {}
    for name, data in rows.items():
        records = data["records"]
        ds = [r for r in records if r["kind"] == "dialogue"]
        follow = [r for r in ds if r["turn"] and not r.get("error")]
        radix[name] = dict(errors=sum(bool(r.get("error")) for r in records), requests=len(records),
                           followups_with_hits=sum(r["cached_tokens"] > 0 for r in follow),
                           followup_hits=[r["cached_tokens"] for r in follow],
                           dialogue_correct=sum(bool(r.get("correct")) for r in ds), dialogue_total=len(ds),
                           mixed_steps=len(data["mixed_steps"]),
                           mixed_tracked_decode_rows=sum(s["tracked_decode_rows"] for s in data["mixed_steps"]))
    def by_id(name):
        return {r["id"]: r for r in rows[name]["records"] if r["kind"] == "dialogue" and not r.get("error")}
    cold, warm, plain = (by_id(n) for n in ("radix-off-mixed-on", "radix-on-mixed-on", "radix-on-mixed-off"))
    pairs = [k for k in warm if k in cold and warm[k]["turn"]]
    live_waves = [dict(mixed=w["setting"], mixed_steps=len(w["mixed_steps"]),
                       errors=sum(bool(r.get("error")) for r in w["records"]),
                       short_max_pause_ms=[r.get("max_pause_ms") for r in w["records"] if r["kind"] == "short"])
                  for w in live["waves"]]
    common = sorted(warm.keys() & plain.keys())
    checks = dict(all_radix_streams_complete=all(v["errors"] == 0 and v["requests"] == 21 for v in radix.values()),
                  all_warm_followups_hit=all(radix[n]["followups_with_hits"] == 8 for n in
                                              ("radix-on-mixed-on", "radix-on-mixed-off")),
                  cold_followups_zero=radix["radix-off-mixed-on"]["followups_with_hits"] == 0,
                  mixed_steps_proven=all((v["mixed_steps"] > 0) == n.endswith("-on") for n, v in radix.items()),
                  same_pids=bool(live["pids_before"]) and all(live["pids_before"].values())
                            and live["pids_before"] == live["pids_after"],
                  no_graph_rerecord=bool(live["graph_before"]) and bool(live["graph_before"][-1]["buckets"])
                                    and live["graph_before"] == live["graph_after"],
                  switches=all(all(s["checks"].values()) for s in live["switches"]),
                  post_switch_waves_complete=all(w["errors"] == 0 for w in live_waves),
                  mixed_off_on_off=[w["mixed_steps"] > 0 for w in live_waves] == [False, True, False])
    return dict(checks=checks, radix=radix, matched_cache_ttft_pairs=len(pairs),
                median_paired_cache_ttft_saved_ms=(statistics.median(cold[k]["ttft_ms"] - warm[k]["ttft_ms"]
                                                                     for k in pairs) if pairs else None),
                mixed_answers_comparable=len(common), mixed_answer_disagreements=[k for k in common
                                                                                if warm[k]["pred"] != plain[k]["pred"]],
                mixed_text_disagreements=[k for k in common if warm[k]["response"] != plain[k]["response"]],
                switch_checks=[s["checks"] for s in live["switches"]],
                switch_wall_s=[s["command"]["end_s"] - s["command"]["start_s"] for s in live["switches"]],
                idle_switch_wall_s=[s["command"]["end_s"] - s["command"]["start_s"] for s in live["idle_controls"]],
                idle_switch_status=[s["command"]["reply"].get("status") for s in live["idle_controls"]],
                live_waves=live_waves)


def worker_checkpoint(model, device="cuda"):
    """A known one-token decoding lane reaches position 256 in a mixed step.

    Inspect every GDN layer's stored convolution and recurrent tensors. A second
    identical request runs its final token in a pure decode step as a control.
    """
    import msgspec
    import torch
    from tests.gpu.test_prefix_cache import state, track
    from tests.units.support.worker import Driver, Worker
    from platforms.cuda_graph import CudaGraphPlatform
    from platforms.torch_eager import TorchEagerPlatform

    class MixedDriver(Driver):
        def records(self, chunks, copies=None, fresh_slots=True, track=None):
            delta, plan, ops = super().records(chunks, copies, fresh_slots, track)
            if set(chunks) == {0, 2}:
                assert chunks[0] == 1 and self.requests[0].computed == self.requests[0].prompt_len == 255
                assert chunks[2] == 97 and self.requests[2].computed == 0
                plan = msgspec.structs.replace(plan, phase="mixed")
            return delta, plan, ops

    cuda = device == "cuda"
    dtype = "bf16" if cuda else "f32"
    w = Worker(json.loads((model / "config.json").read_text()),
               platform=CudaGraphPlatform() if cuda else TorchEagerPlatform(), **{
                   "model.dtype": dtype, "state.gdn.conv_dtype": dtype, "weights.path": str(model),
                   "state.kv.page_size": 16, "state.kv.pages": 256, "state.gdn.slots": 8,
                   "batch.max_rows": 4, "batch.max_context_len": 512, "plan.graph_buckets": [1, 2, 4],
                   "plan.cuda_graph": "required" if cuda else "off"})
    try:
        driver = MixedDriver(w, page_size=16)
        prompt = [17 + 37 * i % 251 for i in range(255)]
        for row in (0, 1):
            driver.add(row, prompt)
        driver.step({0: 255, 1: 255})
        assert driver.requests[0].outputs == driver.requests[1].outputs
        driver.step({1: 1}, track=track([1], [5], [256]))
        driver.add(2, list(reversed(prompt[:97])))
        driver.step({0: 1, 2: 97}, track=track([0, 2], [6, 7], [256, 64]))
        mixed, pure, actual = state(w, 6), state(w, 5), state(w, 0)
        saved_exact = [torch.equal(a, b) for a, b in zip(actual, mixed, strict=True)]
        relative = [float((a - b).norm() / b.norm()) for a, b in zip(mixed, pure, strict=True)]
        return dict(device=device, dtype=dtype, tracked_kinds=["conv", "temporal"], upto=256,
                    mixed_counts=[1, 97], bitwise_equal_to_row=saved_exact, relative_to_pure_decode=relative,
                    sampled_pure=driver.requests[1].outputs, sampled_mixed=driver.requests[0].outputs,
                    checks=dict(exact=all(saved_exact), near_pure_state=max(relative) < .05,
                                same_token=driver.requests[1].outputs == driver.requests[0].outputs))
    finally:
        w.close()


if __name__ == "__main__":
    main()
