"""Verifier: compare NPU output against NumPy reference."""

from __future__ import annotations

import json
from dataclasses import dataclass, asdict

import numpy as np


@dataclass
class CorrectnessReport:
    passed: bool
    num_errors: int
    total_elements: int
    max_abs_error: float
    max_rel_error: float

    def to_json(self) -> str:
        return json.dumps(asdict(self))

    def __str__(self) -> str:
        status = "PASS" if self.passed else "FAIL"
        return (
            f"{status} | errors={self.num_errors}/{self.total_elements} "
            f"| max_abs={self.max_abs_error} | max_rel={self.max_rel_error:.2e}"
        )


def verify(
    npu_output: np.ndarray,
    reference: np.ndarray,
    atol: float = 0.0,
    rtol: float = 0.0,
) -> CorrectnessReport:
    """Compare NPU output to CPU reference.

    For integer dtypes, default is exact match (atol=0, rtol=0).
    For floating point, caller should set appropriate tolerances.
    """
    npu_flat = npu_output.flatten().astype(np.float64)
    ref_flat = reference.flatten().astype(np.float64)

    abs_diff = np.abs(npu_flat - ref_flat)
    max_abs = float(np.max(abs_diff)) if abs_diff.size > 0 else 0.0

    with np.errstate(divide="ignore", invalid="ignore"):
        rel_diff = np.where(ref_flat != 0, abs_diff / np.abs(ref_flat), 0.0)
    max_rel = float(np.max(rel_diff)) if rel_diff.size > 0 else 0.0

    close = np.isclose(npu_flat, ref_flat, atol=atol, rtol=rtol)
    num_errors = int(np.size(close) - np.count_nonzero(close))

    return CorrectnessReport(
        passed=(num_errors == 0),
        num_errors=num_errors,
        total_elements=int(npu_flat.size),
        max_abs_error=max_abs,
        max_rel_error=max_rel,
    )
