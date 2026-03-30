"""Benchmark harness: sweep over regions × configs, collect timing and correctness."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np

from npupy.regions import Region
from npupy.templates.protocol import Config, Template
from npupy.runtime.runner import Runner, RunResult
from npupy.runtime.cpu_runner import CpuRunner
from npupy.verify.verifier import verify, CorrectnessReport


@dataclass
class BenchmarkResult:
    region: str
    config: str
    device: str
    n_runs: int
    median_ms: float
    min_ms: float
    max_ms: float
    cpu_median_ms: float
    speedup: float
    correctness: str  # "PASS" or "FAIL"
    max_abs_error: float

    def to_json(self) -> str:
        return json.dumps(asdict(self))

    def __str__(self) -> str:
        return (
            f"{self.correctness} | {self.region} | {self.config} "
            f"| npu={self.median_ms:.1f}ms | cpu={self.cpu_median_ms:.1f}ms "
            f"| speedup={self.speedup:.1f}x | max_err={self.max_abs_error}"
        )


def _make_inputs(region: Region) -> tuple[np.ndarray, np.ndarray]:
    dtype_map = {"int16": np.int16}
    dt = dtype_map[region.dtype]
    rng = np.random.default_rng(42)
    lhs = rng.integers(0, 256, size=region.lhs_shape, dtype=dt)
    rhs = rng.integers(0, 256, size=region.rhs_shape, dtype=dt)
    return lhs, rhs


def benchmark_single(
    template: Template,
    runner: Runner,
    region: Region,
    config: Config,
    n_warmup: int = 2,
    n_runs: int = 10,
) -> BenchmarkResult:
    """Benchmark a single (region, config) pair."""
    lhs, rhs = _make_inputs(region)
    iron_fn = template.lower(region, config)

    # CPU baseline
    cpu_runner = CpuRunner()
    cpu_times = []
    for _ in range(n_runs):
        cpu_result = cpu_runner.run(region, config, None, lhs, rhs)
        cpu_times.append(cpu_result.run_ms)
    cpu_ref = cpu_result.output
    cpu_median = float(np.median(cpu_times))

    # NPU warmup
    for _ in range(n_warmup):
        runner.run(region, config, iron_fn, lhs, rhs)

    # NPU measured runs
    npu_times = []
    last_result = None
    for _ in range(n_runs):
        result = runner.run(region, config, iron_fn, lhs, rhs)
        npu_times.append(result.run_ms)
        last_result = result

    npu_median = float(np.median(npu_times))
    report = verify(last_result.output, cpu_ref)
    speedup = cpu_median / npu_median if npu_median > 0 else 0.0

    return BenchmarkResult(
        region=str(region),
        config=str(config),
        device=runner.device,
        n_runs=n_runs,
        median_ms=npu_median,
        min_ms=float(np.min(npu_times)),
        max_ms=float(np.max(npu_times)),
        cpu_median_ms=cpu_median,
        speedup=speedup,
        correctness="PASS" if report.passed else "FAIL",
        max_abs_error=report.max_abs_error,
    )


def benchmark_sweep(
    template: Template,
    runner: Runner,
    regions: list[Region],
    n_warmup: int = 2,
    n_runs: int = 10,
    output_path: Path | None = None,
) -> list[BenchmarkResult]:
    """Sweep over regions × config_space, return results and optionally write JSONL."""
    results = []
    for region in regions:
        if not template.match(region):
            continue
        configs = template.config_space(region)
        for config in configs:
            result = benchmark_single(template, runner, region, config, n_warmup, n_runs)
            results.append(result)
            print(result)

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w") as f:
            for r in results:
                f.write(r.to_json() + "\n")
        print(f"\nResults written to {output_path}")

    return results
