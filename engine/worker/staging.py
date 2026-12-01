"""Pinned host staging for asynchronous copies of per-step CPU metadata."""

from __future__ import annotations

import torch


class PinnedUpload:
    def __init__(self) -> None:
        self._buffer: torch.Tensor | None = None
        self._device: torch.device | None = None
        self._events: list[torch.cuda.Event] = []
        self._next = 0

    def upload(self, values: torch.Tensor, device: torch.device) -> torch.Tensor:
        if device.type != "cuda":
            return values.to(device)
        n = values.numel()
        buf = self._buffer
        if buf is None or device != self._device or values.dtype != buf.dtype or n > buf.shape[1]:
            capacity = 1 << (max(64, n) - 1).bit_length()
            buf = torch.empty((8, capacity), dtype=values.dtype, device="cpu", pin_memory=True)
            self._buffer, self._device = buf, device
            self._events = [torch.cuda.Event() for _ in range(len(buf))]
            self._next = 0
        i = self._next
        self._next = (i + 1) % len(buf)
        event = self._events[i]
        if not event.query():
            # DMA still owns this slot. PyTorch's pinned allocator retains a temporary
            # source until its asynchronous copy finishes, including on another stream.
            return values.pin_memory().to(device, non_blocking=True)
        host = buf[i, :n].view(values.shape)
        host.copy_(values)
        result = host.to(device, non_blocking=True)
        event.record(torch.cuda.current_stream(device))
        return result
