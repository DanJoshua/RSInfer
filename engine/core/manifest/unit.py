# Modified 2026-12-01 by DanJoshua: control apply caching and dependency planning.
"""``core.manifest``: check a candidate tree before anything runs (doc/specs/control-plane.md §3)."""

from __future__ import annotations

from collections import OrderedDict
from typing import Any

import msgspec

from core.change.coordinator import PlanInput
from core.common.framework import FrameworkModules
from core.common.result import Diagnostic, Failed, Ok, Result
from core.manifest.checks import ModuleCache, check_tree
from core.sourcetree import snapshot_hashes


class Checker:
    """``ctrl.manifest@1``: the coordinator's static check (``core.change`` RECEIVED -> CHECKED)."""

    def __init__(self, host: Any) -> None:
        self._host = host
        self._framework = FrameworkModules.default()
        self._modules = ModuleCache()
        self._results: OrderedDict[tuple[tuple[tuple[str, str], ...], bytes],
                                   tuple[tuple[Diagnostic, ...], tuple[Diagnostic, ...]]] = OrderedDict()

    async def check(self, inp: PlanInput) -> Result[None]:
        key = (tuple(sorted(inp.new.files.items())), msgspec.json.encode(inp.new.topology))
        if key in self._results:
            self._results.move_to_end(key)
        else:
            with self._host.analysing(inp.new.files) as root:
                errors, warnings = check_tree(root, inp.new.topology, self._framework, self._modules,
                                              snapshot_hashes(inp.new.files))
            self._results[key] = (tuple(errors), tuple(warnings))
            if len(self._results) > 8:
                self._results.popitem(last=False)
        errors, warnings = self._results[key]
        if errors:
            return Failed([*errors, *warnings])
        return Ok(None, list(warnings))


class Unit:
    def __init__(self, ctx: Any, config: Any) -> None:
        ctx.provide("ctrl.manifest@1", Checker(ctx.use("ctrl.self@1")))
