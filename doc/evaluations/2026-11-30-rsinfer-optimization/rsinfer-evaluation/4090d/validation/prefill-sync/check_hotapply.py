"""Apply the worker patch to an idle C4 service between two identical sequential replays."""

import argparse
import hashlib
import json
import sys
import tempfile
from pathlib import Path
from urllib.request import urlopen


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def replay(url, model, post):
    prompts = {"short": "Name one primary color.",
               "long": " blue" * 4608 + "\nWhat color was repeated above?"}
    rows = {}
    for name, prompt in prompts.items():
        result = post(url + "/v1/completions", dict(model=model, prompt=prompt, max_tokens=16,
                      ignore_eos=True, temperature=0, seed=123, stream=False), timeout=180)
        choice = result["choices"][0]
        rows[name] = dict(prompt_sha256=digest(prompt), text_sha256=digest(choice["text"]),
                          text=choice["text"], usage=result["usage"], finish_reason=choice["finish_reason"],
                          identities=result["engine_identities"])
    return rows


def snapshot(run, mechanisms):
    status = mechanisms.control(run, "status")
    if status["rc"]:
        raise RuntimeError(status)
    reply = status["reply"]
    return dict(identity=reply["identity"], busy=reply["busy"], queued=reply["queued"],
                recovery_required=reply["recovery_required"],
                pids={p["proc"]: p["local_pid"] for p in reply["procs"]},
                cuda_graph_records=mechanisms.plan_records(run))


def run_smoke(root, candidate, output):
    sys.path.extend([str(Path(__file__).resolve().parents[1]), str(root / "validation")])
    import test_mechanisms as m
    from tests.scenarios.deploy import post

    output.parent.mkdir(parents=True, exist_ok=True)
    run = Path(tempfile.mkdtemp(prefix="live-", dir=output.parent)) / "run"
    flags = ["--source", str(root / "after-dirb"), "--model", str(root / "qwen35-2b"),
             "--device", "cuda", "--dtype", "bf16", "--conv-dtype", "bf16", "--cuda-graph", "required",
             "--max-rows", "8", "--max-context", "6144", "--token-budget", "4096", "--overlap",
             "--page-size", "16", "--set", "state.kv.pages=2048", "--set", "state.gdn.slots=64",
             "--set", "policy.mixed_chunk=true", "--mem-fraction", "0.68", "--timeout", "180",
             "--disable-radix-cache"]
    report = dict(run=str(run), flags=flags, candidate=str(candidate),
                  checker_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    try:
        with m.served(run, *flags, ready_s=450) as url:
            with urlopen(url + "/v1/models", timeout=10) as response:
                model = json.load(response)["data"][0]["id"]
            report["model"] = model
            old = report["baseline"] = replay(url, model, post)
            before = report["before"] = snapshot(run, m)
            source_args = ("apply", "--source", str(candidate))
            dry = report["dry_run"] = m.control(run, *source_args, "--dry-run")
            # Wait for the scheduler's natural release if a completed HTTP request is still retiring.
            commit = report["apply"] = m.control(run, *source_args, "--wait-empty", "30")
            after = report["after"] = snapshot(run, m)
            new = report["candidate_probes"] = replay(url, model, post)
            planned, actual = dry["reply"] or {}, commit["reply"] or {}
            applied_ids = actual.get("identity", {})
            planned_reload = {p: v.get("reload", []) for p, v in planned.get("processes", {}).items()}
            rebuilt = any("core.plan" in units for units in planned_reload.values())
            graphs, previous = after["cuda_graph_records"], before["cuda_graph_records"]
            report["checks"] = dict(
                planned=dry["rc"] == 0 and planned.get("status") == "planned",
                committed=commit["rc"] == 0 and actual.get("status") == "committed",
                idle_before=not before["busy"] and before["queued"] == 0,
                healthy_after=not after["busy"] and after["queued"] == 0 and not after["recovery_required"],
                identity_changed=before["identity"] != after["identity"] and
                                 applied_ids == planned.get("identity") == {"old": before["identity"], "new": after["identity"]},
                pid_stability=bool(before["pids"]) and all(before["pids"].values()) and before["pids"] == after["pids"],
                graph_capture=bool(previous) and graphs[:len(previous)] == previous and
                              len(graphs) == len(previous) + int(rebuilt) and
                              all(g["mode"] == "required" and sorted(g["buckets"]) == [1, 2, 4, 8] for g in graphs),
                short_and_chunked=0 < old["short"]["usage"]["prompt_tokens"] < 100 and
                                  4096 < old["long"]["usage"]["prompt_tokens"] <= 6144 - 16,
                response_identity=all(row["identities"] == [snap["identity"]]
                                      for rows, snap in [(old, before), (new, after)] for row in rows.values()),
                replies_identical=all(new[k]["usage"]["completion_tokens"] == 16 and
                                      new[k]["finish_reason"] == "length" and all(new[k][f] == old[k][f] for f in
                                      ("text", "text_sha256", "prompt_sha256", "usage", "finish_reason")) for k in old))
    except Exception as exc:
        report["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(report["checks"]), flush=True)
    if not all(report["checks"].values()):
        raise RuntimeError("hot-apply smoke failed; see " + str(output))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="experiment tree containing after-dirb and qwen35-2b")
    parser.add_argument("candidate", type=Path, help="full patched source tree")
    parser.add_argument("output", type=Path, help="JSON result")
    args = parser.parse_args()
    run_smoke(args.root.resolve(), args.candidate.resolve(), args.output.resolve())
