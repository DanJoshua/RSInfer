from pathlib import Path
import shutil
import sys

root = Path(sys.argv[1])
for version in ("base", "after"):
    source = root / f"probe-{version}"
    shutil.copytree(root / version / "engine", source / "engine")

    def edit(path, old, new):
        p = source / "engine" / path
        text = p.read_text()
        assert text.count(old) == 1, (path, old, text.count(old))
        p.write_text(text.replace(old, new))

    path = "core/sched/loop.py"
    edit(path, "        for new in requests.new:\n", """        for new in requests.new:
            print("PROBE recv", new.request, time.monotonic_ns(), len(new.prompt), flush=True)
""")
    edit(path, "        self._defer_until = None\n        tokens, samples = self._in_flight()",
         "        probe_start = time.monotonic_ns()\n        self._defer_until = None\n        tokens, samples = self._in_flight()")
    edit(path, "            self._send_plan(steps)\n", """            self._send_plan(steps)
            probe_end = time.monotonic_ns()
            for probe_step in steps:
                for probe_rid in probe_step.rows.values():
                    print("PROBE plan", probe_rid, probe_step.epoch, probe_start, probe_end, flush=True)
""")
    edit(path, "        flight.answers[rank] = answer\n",
         '        print("PROBE result", record.epoch, time.monotonic_ns(), flush=True)\n        flight.answers[rank] = answer\n')

    path = "core/worker/unit.py"
    edit(path, "    def _take(self, raw: bytes) -> None:\n", "    def _take(self, raw: bytes) -> None:\n        probe_start = time.monotonic_ns()\n")
    edit(path, "            taken.step = out\n", """            taken.step = out
            print("PROBE worker_start", record.epoch, probe_start, time.monotonic_ns(), flush=True)
""")
    edit(path, "        taken.answer = self._record(taken.epoch, (Sampled.SECTION, sampled), (StepStats.SECTION, stats))",
         """        taken.answer = self._record(taken.epoch, (Sampled.SECTION, sampled), (StepStats.SECTION, stats))
        print("PROBE worker_done", taken.epoch, time.monotonic_ns(), stats.host_us, stats.device_us, flush=True)""")

    path = "frontend/http/api.py"
    edit(path, "        if self.failure is not None:\n            raise HTTPException(503, self.failure)",
         "        probe_start = time.monotonic_ns()\n        if self.failure is not None:\n            raise HTTPException(503, self.failure)")
    edit(path, "        uid = self.uid_counter\n",
         '        uid = self.uid_counter\n        print("PROBE frontend", uid, probe_start, time.monotonic_ns(), flush=True)\n')
    edit(path, "            piece = state.decoder.push(new_tokens, final=reason is not None)\n",
         """            piece = state.decoder.push(new_tokens, final=reason is not None)
            print("PROBE deliver", uid, epoch, time.monotonic_ns(), len(new_tokens), len(piece.text), flush=True)
""")
