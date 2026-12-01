"""Time Checker.check on one pre-materialized, content-addressed snapshot."""
import argparse
import asyncio
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
from time import perf_counter_ns


def sample(args, state):
    import msgspec
    from core.change.blobs import BlobStore
    from core.change.coordinator import PlanInput
    from core.change.state import IdentityManifest
    from core.change.types import ChangeSet
    from core.common.ids import Identity
    from core.control.host import ControlPlane
    from core.manifest.unit import Checker
    from core.supervisor.topology import Topology

    class AnalysisHost:
        analysing = ControlPlane.analysing
        snapshot = ControlPlane.snapshot

    host = AnalysisHost()
    host.state_dir = state
    host.blobs = BlobStore(state / "blobs")
    host._pins = {}
    checker = Checker(host)
    files = json.loads((state / "files.json").read_text())
    topology = msgspec.json.decode(args.topology.read_bytes(), type=Topology)
    identity = Identity("baseline")
    base = IdentityManifest(files, config={"policy.mixed_chunk": True}, topology=topology)

    async def measure():
        checks = []
        for i in range(11):
            config = {"policy.mixed_chunk": not base.config["policy.mixed_chunk"]}
            new = msgspec.structs.replace(base, config=config)
            inp = PlanInput(ChangeSet(identity, config=config), identity, base, new, [])
            start = perf_counter_ns()
            result = await checker.check(inp)
            elapsed = perf_counter_ns() - start
            assert result.ok, result.diagnostics
            checks.append(dict(elapsed_ns=elapsed, mixed_chunk=config["policy.mixed_chunk"],
                               diagnostics=hashlib.sha256(msgspec.json.encode(result)).hexdigest(),
                               n_diagnostics=len(result.diagnostics)))
            base.config.update(config)
        return checks

    return asyncio.run(measure())


def main(args, state):
    from core.change.blobs import BlobStore
    from core.control.host import ingest, materialize

    blobs = BlobStore(state / "blobs")
    files = ingest(blobs, args.source)
    root = materialize(blobs, files, state / "snapshots")
    (state / "files.json").write_text(json.dumps(files))
    raw = dict(python=sys.version, machine=platform.machine(), kernel=platform.release(),
               source=str(args.source), snapshot=root.parent.name, n_files=len(files),
               n_python=sum(rel.endswith(".py") for rel in files),
               n_unit_manifests=sum(rel.endswith("/unit.toml") for rel in files),
               topology=str(args.topology), topology_sha256=hashlib.sha256(args.topology.read_bytes()).hexdigest(),
               measurement="perf_counter_ns around await checker.check only, pre-materialized snapshot, fresh "
                           "interpreter and checker per block, config toggles on each call, first call cold",
               runs=[])
    for variant in ["candidate", "baseline", "baseline", "candidate"]:
        engine = getattr(args, variant) / "engine"
        env = dict(os.environ, PYTHONPATH=str(engine), PYTHONDONTWRITEBYTECODE="1")
        argv = [sys.executable, __file__, *sys.argv[1:], "--worker", str(state)]
        checks = json.loads(subprocess.check_output(argv, env=env))
        raw["runs"].append(dict(variant=variant, implementation=str(engine), checks=checks))
    assert len({c["diagnostics"] for run in raw["runs"] for c in run["checks"]}) == 1
    args.output.write_text(json.dumps(raw, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("baseline", "candidate", "source", "topology", "output"):
        parser.add_argument("--" + flag, type=Path, required=True)
    parser.add_argument("--worker", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        print(json.dumps(sample(args, args.worker)))
    else:
        sys.path.insert(0, str(args.candidate / "engine"))
        with tempfile.TemporaryDirectory(dir=args.output.parent) as tmp:
            main(args, Path(tmp))
