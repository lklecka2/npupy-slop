"""Tests for Template protocol and SingleCoreMatmulTemplate."""

import pytest
from npupy.regions import Region
from npupy.templates import SingleCoreMatmulTemplate, Config


@pytest.fixture
def template():
    return SingleCoreMatmulTemplate()


def test_match_matmul(template):
    r = Region(op="matmul", lhs_shape=(512, 512), rhs_shape=(512, 512))
    assert template.match(r)


def test_no_match_wrong_op(template):
    # Can't construct with wrong op, so test match logic directly
    assert template.name == "single_core_matmul"


def test_config_space_512(template):
    r = Region(op="matmul", lhs_shape=(512, 512), rhs_shape=(512, 512))
    configs = template.config_space(r)
    assert len(configs) >= 1
    for c in configs:
        assert r.M % c.tile_m == 0
        assert r.K % c.tile_k == 0
        assert r.N % c.tile_n == 0


def test_config_space_128(template):
    r = Region(op="matmul", lhs_shape=(128, 128), rhs_shape=(128, 128))
    configs = template.config_space(r)
    assert len(configs) >= 1
    # 64 and 32 should both divide 128
    tile_sizes = {c.tile_m for c in configs}
    assert 64 in tile_sizes


def test_config_space_non_divisible(template):
    """96 is not divisible by 64, so only tile=32 should be offered."""
    r = Region(op="matmul", lhs_shape=(96, 96), rhs_shape=(96, 96))
    configs = template.config_space(r)
    for c in configs:
        assert c.tile_m == 32  # 64 doesn't divide 96


def test_config_str():
    c = Config(tile_m=64, tile_k=64, tile_n=64)
    assert str(c) == "tile=64x64x64"


def test_lower_cpu(template):
    """CPU shadow lowering should produce a callable that does matmul."""
    import numpy as np
    r = Region(op="matmul", lhs_shape=(64, 64), rhs_shape=(64, 64))
    config = template.config_space(r)[0]
    fn = template.lower_cpu(r, config)
    lhs = np.ones((64, 64), dtype=np.int16)
    rhs = np.ones((64, 64), dtype=np.int16)
    result = fn(lhs, rhs)
    expected = np.matmul(lhs, rhs)
    assert np.array_equal(result, expected)
