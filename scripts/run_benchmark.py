#!/usr/bin/env python3
"""Run the full benchmark sweep and output results."""

import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from npupy.regions import Region
from npupy.templates import SingleCoreMatmulTemplate
from npupy.runtime import NpuRunner
from npupy.benchmarks import benchmark_sweep


def main():
    template = SingleCoreMatmulTemplate()
    runner = NpuRunner()

    # Define the shape ladder — all sizes that work with tile=64
    regions = [
        # Square
        Region(op="matmul", lhs_shape=(64, 64), rhs_shape=(64, 64)),
        Region(op="matmul", lhs_shape=(128, 128), rhs_shape=(128, 128)),
        Region(op="matmul", lhs_shape=(256, 256), rhs_shape=(256, 256)),
        Region(op="matmul", lhs_shape=(512, 512), rhs_shape=(512, 512)),
        # Rectangular
        Region(op="matmul", lhs_shape=(256, 512), rhs_shape=(512, 128)),
        Region(op="matmul", lhs_shape=(128, 256), rhs_shape=(256, 512)),
        Region(op="matmul", lhs_shape=(512, 128), rhs_shape=(128, 256)),
        Region(op="matmul", lhs_shape=(64, 128), rhs_shape=(128, 64)),
        Region(op="matmul", lhs_shape=(128, 64), rhs_shape=(64, 256)),
    ]

    output_path = Path(__file__).parent.parent / "results" / "benchmark.jsonl"

    print("=" * 80)
    print("NPU Spatial Template Benchmark Sweep")
    print(f"Template: {template.name} | Tile: 64x64x64 | dtype: int16")
    print("=" * 80)
    print()

    results = benchmark_sweep(
        template=template,
        runner=runner,
        regions=regions,
        n_warmup=2,
        n_runs=10,
        output_path=output_path,
    )

    # Summary
    print()
    print("=" * 80)
    print("Summary")
    print("=" * 80)
    passed = sum(1 for r in results if r.correctness == "PASS")
    total = len(results)
    print(f"Correctness: {passed}/{total} PASS")
    if results:
        median_speedups = [r.speedup for r in results if r.correctness == "PASS"]
        if median_speedups:
            import numpy as np
            print(f"Speedup range: {min(median_speedups):.1f}x — {max(median_speedups):.1f}x")
            print(f"Median speedup: {np.median(median_speedups):.1f}x")


if __name__ == "__main__":
    main()
