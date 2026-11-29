# Modified 2026-11-30 by DanJoshua: RSInfer scheduling and decode host overhead optimizations.
"""``policy.compose@1``: prefill first, with optional mixed chunked prefill + decode.

As sglang by default (``get_next_batch_to_run``: "Run prefill first if possible";
``enable_mixed_chunk = False``) and mini-sglang (9a91cfa, ``Scheduler._schedule_next_batch``:
the prefill batch, else the decode batch):

- If any prompt is left to compute, the step runs prefill chunks: first the requests already
  admitted whose prompt is partly computed (the chunked request goes first in both), then the
  waiting requests in the order policy's order, while the token budget lasts. The last one
  takes what is left of the budget, so its prompt is chunked (``PrefillAdder``).
- When ``policy.mixed_chunk`` is enabled, runnable decoding requests are piggybacked (1 token
  each) onto the prefill step, ordered before newly admitted waiting requests so active rows
  reserve KV before new admissions.
- Otherwise every decoding request decodes one token.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from core.contracts.policy import COMPOSE, StepView, Take


class PrefillFirst:
    def __init__(self, min_chunk_tokens: Callable[[], int] = lambda: 0,
                 mixed_chunk: Callable[[], bool] = lambda: False) -> None:
        self.min_chunk_tokens = min_chunk_tokens
        self.mixed_chunk = mixed_chunk

    def compose(self, view: StepView) -> list[Take]:
        prefill_takes: list[Take] = []
        waiting_takes: list[Take] = []
        budget, rows = view.token_budget, view.free_rows
        min_chunk = self.min_chunk_tokens()
        for c in view.prefilling:
            if budget <= 0:
                break
            n = min(budget, c.prompt - c.planned)
            prefill_takes.append(Take(c.request, n))
            budget -= n
        for c in view.waiting:
            if budget <= 0 or rows <= 0:
                break
            need = c.prompt - c.planned
            if (prefill_takes or waiting_takes) and need > budget and budget < min_chunk:
                break
            n = min(budget, need)
            waiting_takes.append(Take(c.request, n))
            budget -= n
            rows -= 1
        if prefill_takes or waiting_takes:
            if self.mixed_chunk() and view.decoding:
                decode_takes = [Take(c.request, 1) for c in view.decoding]
                return [*prefill_takes, *decode_takes, *waiting_takes]
            return [*prefill_takes, *waiting_takes]
        return [Take(c.request, 1) for c in view.decoding]


class Unit:
    def __init__(self, ctx: Any, config: Any) -> None:
        ctx.on_config("policy.min_chunk_tokens", lambda value: None)
        ctx.on_config("policy.mixed_chunk", lambda value: None)
        ctx.provide(COMPOSE, PrefillFirst(lambda: int(config["policy.min_chunk_tokens"]),
                                          lambda: bool(config["policy.mixed_chunk"])))
