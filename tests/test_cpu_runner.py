"""Tests for CpuRunner and Verifier — full CPU shadow path."""

import numpy as np
import pytest

from npupy.regions import Region
from npupy.templates import SingleCoreMatmulTemplate, Config
from npupy.runtime import CpuRunner
from npupy.verify import verify


@pytest.fixture
def template():
    return SingleCoreMatmulTemplate()


@pytest.fixture
def cpu_runner():
    return CpuRunner()


def test_cpu_end_to_end(template, cpu_runner):
    """Region → Template.match → lower_cpu → CpuRunner → Verifier."""
    region = Region(op="matmul", lhs_shape=(128, 128), rhs_shape=(128, 128))
    assert template.match(region)

    config = template.config_space(region)[0]
    cpu_fn = template.lower_cpu(region, config)

    rng = np.random.default_rng(42)
    lhs = rng.integers(0, 256, size=region.lhs_shape, dtype=np.int16)
    rhs = rng.integers(0, 256, size=region.rhs_shape, dtype=np.int16)

    # CPU runner ignores iron_fn, just does np.matmul
    result = cpu_runner.run(region, config, None, lhs, rhs)

    assert result.status == "ok"
    assert result.device == "cpu"
    assert result.run_ms > 0

    # Verify against direct NumPy
    reference = np.matmul(lhs, rhs)
    report = verify(result.output, reference)
    assert report.passed
    assert report.num_errors == 0
    assert report.max_abs_error == 0.0


def test_cpu_rectangular(template, cpu_runner):
    """Non-square matmul should also work."""
    region = Region(op="matmul", lhs_shape=(256, 128), rhs_shape=(128, 64))
    config = template.config_space(region)[0]
    rng = np.random.default_rng(123)
    lhs = rng.integers(0, 100, size=region.lhs_shape, dtype=np.int16)
    rhs = rng.integers(0, 100, size=region.rhs_shape, dtype=np.int16)

    result = cpu_runner.run(region, config, None, lhs, rhs)
    reference = np.matmul(lhs, rhs)
    report = verify(result.output, reference)
    assert report.passed


def test_verifier_detects_errors():
    """Verifier should fail when outputs differ."""
    a = np.array([1, 2, 3], dtype=np.int16)
    b = np.array([1, 2, 4], dtype=np.int16)
    report = verify(a, b)
    assert not report.passed
    assert report.num_errors == 1
    assert report.max_abs_error == 1.0
