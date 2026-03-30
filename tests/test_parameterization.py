"""Phase 3: Parameterization tests — multiple sizes and tile configs on real NPU."""

import numpy as np
import pytest

from npupy.regions import Region
from npupy.templates import SingleCoreMatmulTemplate
from npupy.runtime import NpuRunner
from npupy.verify import verify


@pytest.fixture(scope="module")
def template():
    return SingleCoreMatmulTemplate()


@pytest.fixture(scope="module")
def npu_runner():
    return NpuRunner()


# Square matrices with tile=64
@pytest.mark.parametrize("size", [128, 256, 512])
def test_square_tile64(template, npu_runner, size):
    region = Region(op="matmul", lhs_shape=(size, size), rhs_shape=(size, size))
    config = template.config_space(region)[0]  # tile=64
    assert config.tile_m == 64
    iron_fn = template.lower(region, config)

    rng = np.random.default_rng(size)
    lhs = rng.integers(0, 64, size=region.lhs_shape, dtype=np.int16)
    rhs = rng.integers(0, 64, size=region.rhs_shape, dtype=np.int16)

    result = npu_runner.run(region, config, iron_fn, lhs, rhs)
    reference = np.matmul(lhs, rhs)
    report = verify(result.output, reference)
    print(f"\n{region} | {config} | {report}")
    assert report.passed, f"Failed: {region} {config}: {report}"


# Rectangular matrices with tile=64
@pytest.mark.parametrize("M,K,N", [
    (256, 512, 128),
    (128, 256, 512),
    (512, 128, 256),
    (64, 64, 64),
])
def test_rectangular_tile64(template, npu_runner, M, K, N):
    region = Region(op="matmul", lhs_shape=(M, K), rhs_shape=(K, N))
    configs = template.config_space(region)
    if not configs:
        pytest.skip(f"No valid configs for {M}x{K}x{N}")
    config = configs[0]
    iron_fn = template.lower(region, config)

    rng = np.random.default_rng(M * K * N)
    lhs = rng.integers(0, 64, size=region.lhs_shape, dtype=np.int16)
    rhs = rng.integers(0, 64, size=region.rhs_shape, dtype=np.int16)

    result = npu_runner.run(region, config, iron_fn, lhs, rhs)
    reference = np.matmul(lhs, rhs)
    report = verify(result.output, reference)
    print(f"\n{region} | {config} | {report}")
    assert report.passed, f"Failed: {region} {config}: {report}"


    # tile=32 requires kernel tuning — deferred to stretch goals
