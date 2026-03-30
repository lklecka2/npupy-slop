"""Tests for NpuRunner — real NPU execution (requires hardware)."""

import numpy as np
import pytest

from npupy.regions import Region
from npupy.templates import SingleCoreMatmulTemplate
from npupy.runtime import NpuRunner
from npupy.verify import verify


@pytest.fixture
def template():
    return SingleCoreMatmulTemplate()


@pytest.fixture
def npu_runner():
    return NpuRunner()


def test_npu_512x512_int16(template, npu_runner):
    """Phase 2 gate: 512x512 int16 matmul on real NPU matches NumPy."""
    region = Region(op="matmul", lhs_shape=(512, 512), rhs_shape=(512, 512))
    config = template.config_space(region)[0]  # tile=64x64x64
    iron_fn = template.lower(region, config)

    rng = np.random.default_rng(42)
    lhs = rng.integers(0, 256, size=region.lhs_shape, dtype=np.int16)
    rhs = rng.integers(0, 256, size=region.rhs_shape, dtype=np.int16)

    result = npu_runner.run(region, config, iron_fn, lhs, rhs)

    assert result.status == "ok"
    assert result.device == "npu"
    assert result.run_ms > 0

    reference = np.matmul(lhs, rhs)
    report = verify(result.output, reference)
    print(f"\n{report}")
    assert report.passed, f"NPU output mismatch: {report}"
