"""Offline replay: PYTHONPATH=OPT/engine python profile_source.py /path/to/old/run > profile.json

Reads only the old run. Temporary snapshots live on its filesystem. Uses real saved change-sets,
blob contents, topology, desired placements and per-process configuration, with local introspection
replies reconstructed from journaled plans (no GPU, RPC latency, reads or derived artifacts).
"""
import argparse
import asyncio
import functools
import json
import sqlite3
import tempfile
from collections import defaultdict
from contextlib import ExitStack, closing, contextmanager
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import msgspec
import core.control.host as ctl
import core.deps.planner as deps
import core.deps.unit as unit
import core.manifest.checks as checks
import core.sourcetree as st
from core.change.blobs import BlobStore
from core.change.coordinator import PlanInput
from core.change.state import apply_changeset, decode_manifest
from core.change.types import ActionPlan, ChangeSet
from core.common.ids import Identity, ProcId
from core.common.result import Ok
from core.manifest.unit import Checker
from core.supervisor.protocol import ProcIntrospection, UnitBrief
from core.supervisor.supervisor import ProcStatus
from unit.runtime import InstanceState

POLICY = "engine/policies/prefill_first/unit.py"


class Times:
    def __init__(self):
        self.totals = defaultdict(lambda: [0, 0.0, 0.0])
        self.stack = []

    @contextmanager
    def span(self, name):
        frame = [perf_counter(), 0.0]
        self.stack.append(frame)
        try:
            yield
        finally:
            wall = perf_counter() - frame[0]
            self.stack.pop()
            if self.stack:
                self.stack[-1][1] += wall
            rec = self.totals[name]
            rec[0] += 1
            rec[1] += wall
            rec[2] += wall - frame[1]

    def hook(self, stack, owner, field, label):
        original = getattr(owner, field)
        @functools.wraps(original)
        def timed(*a, **kw):
            with self.span(label):
                return original(*a, **kw)
        stack.enter_context(patch.object(owner, field, timed))

    def result(self):
        out = {k: dict(calls=n, inclusive_s=incl, exclusive_s=excl)
               for k, (n, incl, excl) in self.totals.items()}
        self.totals.clear()
        return out


class Host:
    snapshot = ctl.ControlPlane.snapshot
    analysing = ctl.ControlPlane.analysing

    def __init__(self, tmp, blobs):
        self.state_dir = tmp
        self.blobs = blobs
        self._pins = {}

    def introspect_self(self):
        return self.control

    async def call(self, proc, _msg):
        return Ok(self.intro[proc])


def introspection(plan, identity):
    return ProcIntrospection(plan.proc, identity, [UnitBrief(u.id, InstanceState.ACTIVE) for u in plan.units],
                             config={k: e.value for k, e in plan.config.items()})


def samples(run, blobs):
    db = (run / "control/events.sqlite").resolve()
    query = """SELECT c.id,c.base,i.manifest_hash,c.changeset_hash,c.plan_json,c.finished_at-c.created_at
                 FROM changes c JOIN identities i ON c.base=i.identity
                WHERE c.status='planned' ORDER BY c.id"""
    with closing(sqlite3.connect(f"{db.as_uri()}?mode=ro", uri=True)) as conn:
        for cid, identity, manifest, change, plan, wall in conn.execute(query):
            raw = blobs.get(change)
            if raw is None:
                continue
            cs = msgspec.msgpack.decode(raw, type=ChangeSet)
            if set(cs.files) == {POLICY}:
                yield cid, Identity(identity), decode_manifest(blobs.get(manifest)), cs, msgspec.json.decode(
                    plan.encode(), type=ActionPlan), wall


async def replay(run, tmp):
    blob_dir = run / "control/blobs"
    if not blob_dir.is_dir():
        raise ValueError(f"missing saved blob store {blob_dir}")
    host = Host(tmp, BlobStore(blob_dir))
    rows = list(samples(run, host.blobs))
    if not rows:
        raise ValueError("no saved one-file planned changes with available change-set blobs")
    _, identity, base, _, previous, _ = rows[0]
    tree = st.read_tree(host.snapshot(base.files))
    after = [p.plan_after for p in previous.procs if p.plan_after]
    host.intro = {p.proc: introspection(p, identity) for p in after}
    control = ProcId(base.topology.hosts[0].id, "control", 0)
    control_plan = deps._process_plan(control, tree.role_units(base.topology, "control"), tree, base.config)
    host.control = introspection(control_plan, identity)
    statuses = [ProcStatus(p, "RUNNING", identity, i.units) for p, i in host.intro.items()]
    checker, planner = Checker(host), unit.Planner(host, host)
    times = Times()

    async def measure(cs, manifest):
        inp = PlanInput(cs, cs.base, manifest, apply_changeset(manifest, cs), statuses)
        with times.span("check_and_plan"):
            with times.span("Checker.check"):
                checked = await checker.check(inp)
            if not isinstance(checked, Ok):
                raise RuntimeError(checked)
            with times.span("Planner.plan"):
                planned = await planner.plan(inp)
            if not isinstance(planned, Ok):
                raise RuntimeError(planned)
        return planned.value

    with ExitStack() as stack:
        targets = [(ctl, "materialize", "snapshot.materialize"), (BlobStore, "get", "blob.get"),
                   (Path, "write_bytes", "snapshot.write_bytes"), (checks, "read_tree", "manifest.read_tree"),
                   (unit, "read_tree", "deps.read_tree"), (st, "scan_root", "tree.scan_modules"),
                   (st, "load_manifest", "tree.load_manifest"), (unit, "plan", "deps.derive_plan"),
                   (deps._Planner, "_graph", "deps.build_graph"), (deps, "imports_of", "deps.import_miss"),
                   (checks, "_analyse_file", "manifest.analyse_file"), (unit, "deepcopy", "deps.copy_result")]
        for phase in ("_entries", "_config", "_roles", "_imports", "_modules", "_natives", "_parse_all"):
            targets.append((checks, phase, "manifest." + phase[1:]))
        for owner, field, label in targets:
            if hasattr(owner, field):
                times.hook(stack, owner, field, label)
        await measure(ChangeSet(base=identity), base)
        warmup = times.result()
        records = []
        for cid, ident, manifest, cs, expected, wall in rows:
            if manifest != base or ident != identity:
                raise RuntimeError("source samples have distinct running identities; use one A/B arm")
            actual = await measure(cs, manifest)
            def reloads(plan):
                return {str(p.proc): [s.id for s in p.reload.units_to_reload] for p in plan.procs if p.reload}
            records.append(dict(change_id=cid, original_planned_journal_s=wall, instrumented=times.result(),
                                planned_reloads=reloads(actual), journal_reloads=reloads(expected)))
    return dict(run=str(run), source_modules=len(tree.modules), processes=list(map(str, host.intro)),
                scope="Offline scratch snapshots; local RPC stubs; inclusive timings overlap, exclusive timings add.",
                warmup=warmup, measurements=records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="control-profile-", dir=args.run.resolve().parent) as tmp:
        print(json.dumps(asyncio.run(replay(args.run.resolve(), Path(tmp))), indent=2))
