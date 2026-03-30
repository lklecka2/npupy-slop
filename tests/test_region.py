"""Tests for Region specification."""

import pytest
from npupy.regions import Region


def test_valid_square_region():
    r = Region(op="matmul", lhs_shape=(512, 512), rhs_shape=(512, 512), dtype="int16")
    assert r.M == 512
    assert r.K == 512
    assert r.N == 512


def test_valid_rectangular_region():
    r = Region(op="matmul", lhs_shape=(256, 512), rhs_shape=(512, 128), dtype="int16")
    assert r.M == 256
    assert r.K == 512
    assert r.N == 128


def test_unsupported_op():
    with pytest.raises(ValueError, match="Unsupported op"):
        Region(op="conv2d", lhs_shape=(64, 64), rhs_shape=(64, 64))


def test_unsupported_dtype():
    with pytest.raises(ValueError, match="Unsupported dtype"):
        Region(op="matmul", lhs_shape=(64, 64), rhs_shape=(64, 64), dtype="float32")


def test_inner_dimension_mismatch():
    with pytest.raises(ValueError, match="Inner dimensions must match"):
        Region(op="matmul", lhs_shape=(64, 128), rhs_shape=(64, 64))


def test_negative_dimension():
    with pytest.raises(ValueError, match="must be positive"):
        Region(op="matmul", lhs_shape=(-1, 64), rhs_shape=(64, 64))


def test_json_roundtrip():
    r = Region(op="matmul", lhs_shape=(256, 512), rhs_shape=(512, 128), dtype="int16")
    r2 = Region.from_json(r.to_json())
    assert r == r2


def test_intrinsic():
    r = Region(op="matmul", lhs_shape=(64, 64), rhs_shape=(64, 64), dtype="int16")
    assert r.intrinsic == (8, 2, 8)


def test_str():
    r = Region(op="matmul", lhs_shape=(512, 512), rhs_shape=(512, 512))
    assert str(r) == "matmul 512x512x512 int16"
