#!/usr/bin/env python3
"""Demo: the success criteria from CLAUDE.md in one script."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
from npupy.regions import Region
from npupy.templates import SingleCoreMatmulTemplate
from npupy.runtime import NpuRunner, CpuRunner
from npupy.verify import verify


def demo(M, K, N):
    region = Region(op="matmul", lhs_shape=(M, K), rhs_shape=(K, N), dtype="int16")
    template = SingleCoreMatmulTemplate()

    assert template.match(region), f"Template does not match {region}"
    configs = template.config_space(region)
    assert configs, f"No valid configs for {region}"
    config = configs[0]

    iron_fn = template.lower(region, config)

    rng = np.random.default_rng(42)
    lhs = rng.integers(0, 256, size=region.lhs_shape, dtype=np.int16)
    rhs = rng.integers(0, 256, size=region.rhs_shape, dtype=np.int16)

    # NPU run
    npu_runner = NpuRunner()
    npu_result = npu_runner.run(region, config, iron_fn, lhs, rhs)

    # CPU baseline
    cpu_runner = CpuRunner()
    cpu_result = cpu_runner.run(region, config, None, lhs, rhs)

    # Verify
    report = verify(npu_result.output, cpu_result.output)

    status = "PASS" if report.passed else "FAIL"
    print(
        f"{status} | {M}x{K}x{N} {region.dtype} | {config} "
        f"| npu={npu_result.run_ms:.1f}ms | cpu={cpu_result.run_ms:.1f}ms "
        f"| max_err={report.max_abs_error:.0f}"
    )
    return report.passed


def main():
    print("NPU Spatial Template System — Demo")
    print("=" * 60)

    sizes = [
        (64, 64, 64),
        (128, 128, 128),
        (256, 256, 256),
        (512, 512, 512),
        (256, 512, 128),
        (128, 256, 512),
    ]

    all_passed = True
    for M, K, N in sizes:
        if not demo(M, K, N):
            all_passed = False

    print("=" * 60)
    if all_passed:
        print("All tests PASSED")
    else:
        print("Some tests FAILED")
        sys.exit(1)


if __name__ == "__main__":
    main()
