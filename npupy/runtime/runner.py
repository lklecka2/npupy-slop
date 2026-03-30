"""Runner protocol and RunResult dataclass."""

from __future__ import annotations

import json
from dataclasses import dataclass, asdict, field
from typing import Protocol, runtime_checkable

import numpy as np

from npupy.regions import Region
from npupy.templates.protocol import Config


@dataclass
class RunResult:
    output: np.ndarray
    compile_ms: float = 0.0
    run_ms: float = 0.0
    status: str = "ok"
    device: str = "unknown"

    def to_json(self) -> str:
        d = asdict(self)
        d.pop("output")
        return json.dumps(d)


@runtime_checkable
class Runner(Protocol):
    def run(
        self,
        region: Region,
        config: Config,
        iron_fn,
        lhs: np.ndarray,
        rhs: np.ndarray,
    ) -> RunResult: ...
