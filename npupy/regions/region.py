"""Region: a high-level specification of an array operation to accelerate."""

from __future__ import annotations

import json
from dataclasses import dataclass, asdict

SUPPORTED_OPS = {"matmul"}
SUPPORTED_DTYPES = {"int16"}

# AIE2P intrinsic sizes for int16 matmul
INTRINSIC = {"int16": (8, 2, 8)}  # (r, s, t)


@dataclass(frozen=True)
class Region:
    op: str
    lhs_shape: tuple[int, int]
    rhs_shape: tuple[int, int]
    dtype: str = "int16"

    def __post_init__(self):
        if self.op not in SUPPORTED_OPS:
            raise ValueError(f"Unsupported op {self.op!r}, must be one of {SUPPORTED_OPS}")
        if self.dtype not in SUPPORTED_DTYPES:
            raise ValueError(f"Unsupported dtype {self.dtype!r}, must be one of {SUPPORTED_DTYPES}")
        if len(self.lhs_shape) != 2 or len(self.rhs_shape) != 2:
            raise ValueError("lhs_shape and rhs_shape must be 2D")
        M, K1 = self.lhs_shape
        K2, N = self.rhs_shape
        if K1 != K2:
            raise ValueError(f"Inner dimensions must match: lhs K={K1} != rhs K={K2}")
        for dim_name, dim_val in [("M", M), ("K", K1), ("N", N)]:
            if dim_val <= 0:
                raise ValueError(f"{dim_name} must be positive, got {dim_val}")

    @property
    def M(self) -> int:
        return self.lhs_shape[0]

    @property
    def K(self) -> int:
        return self.lhs_shape[1]

    @property
    def N(self) -> int:
        return self.rhs_shape[1]

    @property
    def intrinsic(self) -> tuple[int, int, int]:
        return INTRINSIC[self.dtype]

    def to_json(self) -> str:
        return json.dumps(asdict(self))

    @classmethod
    def from_json(cls, s: str) -> Region:
        d = json.loads(s)
        d["lhs_shape"] = tuple(d["lhs_shape"])
        d["rhs_shape"] = tuple(d["rhs_shape"])
        return cls(**d)

    def __str__(self) -> str:
        return f"{self.op} {self.M}x{self.K}x{self.N} {self.dtype}"
