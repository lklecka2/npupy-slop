"""CpuRunner: executes regions via NumPy for shadow testing and baseline timing."""

from __future__ import annotations

import time

import numpy as np

from npupy.regions import Region
from npupy.templates.protocol import Config
from npupy.runtime.runner import RunResult


class CpuRunner:
    device = "cpu"

    def run(
        self,
        region: Region,
        config: Config,
        iron_fn,
        lhs: np.ndarray,
        rhs: np.ndarray,
    ) -> RunResult:
        t0 = time.perf_counter()
        output = np.matmul(lhs, rhs)
        t1 = time.perf_counter()
        return RunResult(
            output=output,
            run_ms=(t1 - t0) * 1000,
            status="ok",
            device=self.device,
        )
