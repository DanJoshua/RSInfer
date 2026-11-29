"""Build isolated instrumented sources for the localhost fixed-wave benchmark."""
from pathlib import Path
import shutil
import sys


def edit(path, anchor, replacement):
    source = path.read_text()
    if source.count(anchor) != 1:
        raise ValueError(f"{path}: expected one occurrence of {anchor!r}")
    path.write_text(source.replace(anchor, replacement))


root = Path(sys.argv[1])
for variant in ("base", "after"):
    destination = root / f"fixed-{variant}"
    shutil.copytree(root / f"probe-{variant}", destination)
    frontend = destination / "engine/frontend/http/api.py"
    edit(frontend, "self.uid_counter = secrets.randbits(30) << 32", "self.uid_counter = 1")
    edit(frontend, "request: OpenAICompletionRequest, *, chat: bool) -> int:\n        probe_start",
         "request: OpenAICompletionRequest, *, chat: bool, pending=None) -> int:\n        probe_start")
    edit(frontend, "        try:\n            sent = await self.channel.send(Requests(new=[new]))",
         """        if pending is not None:
            pending.append(new)
            return uid
        try:
            sent = await self.channel.send(Requests(new=[new]))""")
    edit(frontend, "    @app.post(\"/v1/chat/completions\")", '''    @app.post("/benchmark/fixed-wave")
    async def fixed_wave(batch: list[OpenAICompletionRequest]) -> Any:
        pending = []
        uids = [await manager._submit(req, chat=False, pending=pending) for req in batch]
        sent = await manager.channel.send(Requests(new=pending))
        if sent is None:
            for uid in uids:
                manager.forget(uid)
            raise HTTPException(503, "scheduler unavailable")
        for uid in uids:
            manager.states[uid].incarnation = sent

        async def stream() -> AsyncGenerator[bytes]:
            events = asyncio.Queue()

            async def forward(uid: int) -> None:
                try:
                    async for frame in manager.stream_completions(uid, False):
                        if frame != b"data: [DONE]\\n\\n":
                            await events.put(frame)
                finally:
                    await events.put(None)

            tasks = [asyncio.create_task(forward(uid)) for uid in uids]
            try:
                done = 0
                while done < len(tasks):
                    frame = await events.get()
                    if frame is None:
                        done += 1
                    else:
                        yield frame
                await asyncio.gather(*tasks)
                yield b"data: [DONE]\\n\\n"
            finally:
                for task in tasks:
                    task.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)

        return StreamingResponse(stream(), media_type="text/event-stream")

    @app.post("/v1/chat/completions")''')
    worker = destination / "engine/core/worker/unit.py"
    edit(worker, "import time\n", "import hashlib\nimport time\n")
    edit(worker, '            print("PROBE worker_start", record.epoch, probe_start, time.monotonic_ns(), flush=True)',
         '''            print("PROBE worker_start", record.epoch, probe_start, time.monotonic_ns(), flush=True)
            print("PROBE plan_hash", record.epoch, hashlib.sha256(raw).hexdigest(), flush=True)''')
    edit(worker, '        print("PROBE worker_done", taken.epoch, time.monotonic_ns(), stats.host_us, stats.device_us, flush=True)',
         '''        print("PROBE worker_done", taken.epoch, time.monotonic_ns(), stats.host_us, stats.device_us, flush=True)
        print("PROBE sampled", taken.epoch, *sampled.tokens.values(), flush=True)''')
