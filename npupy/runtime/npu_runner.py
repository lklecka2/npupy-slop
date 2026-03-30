"""NpuRunner: executes IRON JIT-compiled functions on the Ryzen AI NPU."""

from __future__ import annotations

import time

import numpy as np

from npupy.regions import Region
from npupy.templates.protocol import Config
from npupy.runtime.runner import RunResult


class NpuRunner:
    device = "npu"

    def run(
        self,
        region: Region,
        config: Config,
        iron_fn,
        lhs: np.ndarray,
        rhs: np.ndarray,
    ) -> RunResult:
        import aie.iron as iron

        dtype_map = {"int16": np.int16}
        element_type = dtype_map[region.dtype]

        # Allocate NPU-accessible buffers
        input0 = iron.tensor(lhs, dtype=element_type, device="npu")
        input1 = iron.tensor(rhs, dtype=element_type, device="npu")
        output = iron.zeros(region.M * region.N, dtype=element_type, device="npu")

        # JIT compile + run (IRON caches the compilation)
        t0 = time.perf_counter()
        iron_fn(input0, input1, output)
        t1 = time.perf_counter()

        # Copy data out of NPU-mapped memory before it becomes invalid
        result = np.array(output.numpy(), copy=True).reshape(region.M, region.N)

        return RunResult(
            output=result,
            run_ms=(t1 - t0) * 1000,
            status="ok",
            device=self.device,
        )
