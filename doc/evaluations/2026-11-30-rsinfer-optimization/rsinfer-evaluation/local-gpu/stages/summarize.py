"""Join the HTTP, scheduler and worker measurements of a serial-request trace."""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import median


def read_events(folder, skip=()):
    events = defaultdict(dict)
    for logfile in folder.glob("*/log"):
        for line in logfile.read_text().splitlines():
            if not line.startswith("PROBE "):
                continue
            _, kind, *values = line.split()
            if kind in skip:
                continue
            if kind == "plan":
                events[kind].setdefault(int(values[0]), []).append(tuple(map(int, values[1:])))
            elif kind == "deliver":
                events[kind].setdefault(int(values[0]), []).append(tuple(map(int, values[1:])))
            else:
                events[kind][int(values[0])] = tuple(
                    float(v) if "." in v else int(v) for v in values[1:]
                )
    return events


def run_rows(http, events):
    for request in http:
        if "uid" not in request:
            continue
        uid = request["uid"]
        prompt_len = request.get("tokens", request.get("warmup_tokens"))
        arrival, actual_len = events["recv"][uid]
        assert prompt_len == actual_len
        frontend_start, encoded = events["frontend"][uid]
        token_epoch, delivered, _, _ = next(row for row in events["deliver"][uid] if row[3] > 0)
        plans = [(epoch, start, end) for epoch, start, end in events["plan"][uid] if epoch <= token_epoch]
        assert len(plans) == 1, plans
        epoch, plan_start, plan_end = plans[0]
        worker_start, worker_submitted = events["worker_start"][epoch]
        worker_done, host_us, device_us = events["worker_done"][epoch]
        (result,) = events["result"][epoch]
        duration = lambda begin, end: (end - begin) / 1e6
        first_text = request["start"] + round(request["ttft_ms"] * 1e6)
        yield {
            **request,
            "prompt_tokens": prompt_len,
            "client_to_frontend_ms": duration(request["start"], frontend_start),
            "frontend_ms": duration(frontend_start, encoded),
            "frontend_to_sched_ms": duration(encoded, arrival),
            "scheduler_queue_ms": duration(arrival, plan_start),
            "scheduler_plan_ms": duration(plan_start, plan_end),
            "plan_to_worker_ms": duration(plan_end, worker_start),
            "worker_ms": duration(worker_start, worker_done),
            "worker_submit_ms": duration(worker_start, worker_submitted),
            "worker_reported_host_ms": host_us / 1000,
            "worker_cuda_event_span_ms": device_us / 1000,
            "worker_to_sched_ms": duration(worker_done, result),
            "scheduler_to_frontend_ms": duration(result, delivered),
            "frontend_to_client_ms": duration(delivered, first_text),
            "first_sse_ms": duration(request["start"], request["first_event"]),
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    requests = json.loads((args.source / "cuda-probe-repeat.json").read_text())
    runs = sorted({request["run"] for request in requests})
    rows = []
    for run in runs:
        events = read_events(args.source / f"cuda-probe-repeat-{run}/host-a/snapshots/.run")
        rows.extend(run_rows((request for request in requests if request["run"] == run), events))
    summary = {}
    for count in (128, 512):
        summary[count] = {}
        for variant in ("base", "after"):
            sample = [row for row in rows if row.get("tokens") == count and row["variant"] == variant]
            summary[count][variant] = {
                "count": len(sample),
                **{key: median(row[key] for row in sample) for key in sample[0] if key.endswith("_ms")},
            }
    args.output.write_text(json.dumps({"median_ms": summary, "requests": rows}, indent=2) + "\n")


if __name__ == "__main__":
    main()
