"""SingleCoreMatmulTemplate: generates parameterized IRON programs for matmul."""

from __future__ import annotations

import os
from typing import Callable

import numpy as np

from npupy.regions import Region
from npupy.templates.protocol import Config

KERNEL_DIR = os.path.join(os.path.dirname(__file__), "..", "kernels")


class SingleCoreMatmulTemplate:
    name = "single_core_matmul"

    def match(self, region: Region) -> bool:
        if region.op != "matmul":
            return False
        if region.dtype not in ("int16",):
            return False
        return True

    # The Runtime sequence encodes one task_group per tile row (M/m).
    # Too many tile rows overflow the AIE program memory during compilation.
    # Empirically: 512/64=8 rows works, 1024/64=16 fails, 192/64=3 fails
    # because instruction count also depends on N/n columns per row.
    # Conservative: limit total output tiles (M/m * N/n) to 64.
    MAX_OUTPUT_TILES = 64

    def config_space(self, region: Region) -> list[Config]:
        r, s, t = region.intrinsic
        configs = []
        for tile in [64]:
            m, k, n = tile, tile, tile
            if m % r != 0 or k % s != 0 or n % t != 0:
                continue
            if region.M % m != 0 or region.K % k != 0 or region.N % n != 0:
                continue
            # Skip configs that would overflow AIE program memory
            output_tiles = (region.M // m) * (region.N // n)
            if output_tiles > self.MAX_OUTPUT_TILES:
                continue
            configs.append(Config(tile_m=m, tile_k=k, tile_n=n))
        return configs

    def lower(self, region: Region, config: Config) -> Callable:
        """Return a callable IRON function for NPU execution.

        The returned function has signature (input0, input1, output) -> None
        and is decorated with @iron.jit.
        """
        return _build_iron_matmul(
            region.M, region.K, region.N,
            config.tile_m, config.tile_k, config.tile_n,
            region.dtype,
        )

    def lower_cpu(self, region: Region, config: Config) -> Callable:
        """Return a CPU (NumPy) callable for shadow execution."""
        def cpu_matmul(lhs: np.ndarray, rhs: np.ndarray) -> np.ndarray:
            return np.matmul(lhs, rhs)
        return cpu_matmul


def _build_iron_matmul(M, K, N, m, k, n, dtype_str):
    """Construct an IRON JIT-compiled matmul function parameterized by dimensions."""
    import aie.iron as iron
    from aie.iron import ExternalFunction, Kernel, ObjectFifo, Program, Runtime, Worker
    from aie.iron.placers import SequentialPlacer
    from aie.iron.controlflow import range_
    from aie.helpers.taplib import TensorAccessPattern, TensorTiler2D
    from aie.utils.config import cxx_header_path

    dtype_map = {"int16": np.int16}
    element_type = dtype_map[dtype_str]

    # AIE2P intrinsic sizes
    r, s, t = 8, 2, 8

    # Select kernel file matching tile size
    if m == 32 and k == 32 and n == 32:
        kernel_src = os.path.join(KERNEL_DIR, "matrix_multiplication_32.cc")
    else:
        kernel_src = os.path.join(KERNEL_DIR, "matrix_multiplication.cc")

    @iron.jit(is_placed=False)
    def matmul_iron(input0, input1, output):
        A_ty = np.ndarray[(M, K), np.dtype[element_type]]
        B_ty = np.ndarray[(K, N), np.dtype[element_type]]
        C_ty = np.ndarray[(M, N), np.dtype[element_type]]
        a_ty = np.ndarray[(m, k), np.dtype[element_type]]
        b_ty = np.ndarray[(k, n), np.dtype[element_type]]
        c_ty = np.ndarray[(m, n), np.dtype[element_type]]

        # ObjectFIFOs for data movement through memory hierarchy
        fifo_A_L3L2 = ObjectFifo(a_ty, name="A_L3L2")
        tap_A_L2L1 = TensorTiler2D.group_tiler((m, k), (r, s), (m // r, k // s))[0]
        fifo_A_L2L1 = fifo_A_L3L2.cons().forward(
            dims_to_stream=tap_A_L2L1.transformation_dims, name="A_L2L1"
        )

        fifo_B_L3L2 = ObjectFifo(b_ty, name="B_L3L2")
        tap_B_L2L1 = TensorTiler2D.group_tiler((k, n), (s, t), (k // s, n // t))[0]
        fifo_B_L2L1 = fifo_B_L3L2.cons().forward(
            dims_to_stream=tap_B_L2L1.transformation_dims, name="B_L2L1"
        )

        fifo_C_L1L2 = ObjectFifo(c_ty, name="C_L1L2")
        tap_C_L1L2 = TensorAccessPattern(
            tensor_dims=(m, n),
            offset=0,
            sizes=[m // r, r, n // t, t],
            strides=[r * n, t, r * t, 1],
        )
        fifo_C_L2L3 = fifo_C_L1L2.cons().forward(
            dims_to_stream=tap_C_L1L2.transformation_dims, name="C_L2L3"
        )

        # AIE kernel
        matmul_kernel = ExternalFunction(
            "matrix_multiplication",
            source_file=kernel_src,
            arg_types=[a_ty, b_ty, c_ty],
            include_dirs=[cxx_header_path()],
        )

        def core_fn(of_a, of_b, of_c, matmul):
            for _ in range_(M // m * N // n):
                elem_out = of_c.acquire(1)
                for i in range_(m):
                    for j in range_(n):
                        elem_out[i, j] = 0
                for _ in range_(K // k):
                    elem_in_a = of_a.acquire(1)
                    elem_in_b = of_b.acquire(1)
                    matmul(elem_in_a, elem_in_b, elem_out)
                    of_a.release(1)
                    of_b.release(1)
                of_c.release(1)

        worker = Worker(
            core_fn,
            [fifo_A_L2L1.cons(), fifo_B_L2L1.cons(), fifo_C_L1L2.prod(), matmul_kernel],
        )

        # Host-device data movement
        a_taps = TensorTiler2D.group_tiler(
            (M, K), (m, k), (1, K // k), pattern_repeat=(N // n)
        )
        b_tap = TensorTiler2D.group_tiler(
            (K, N), (k, n), (K // k, N // n), tile_group_col_major=True
        )[0]
        c_taps = TensorTiler2D.group_tiler((M, N), (m, n), (1, N // n))

        rt = Runtime()
        with rt.sequence(A_ty, B_ty, C_ty) as (A, B, C):
            rt.start(worker)
            for tile_row in range(M // m):
                task_group = rt.task_group()
                rt.fill(fifo_A_L3L2.prod(), A, tap=a_taps[tile_row], task_group=task_group)
                rt.fill(fifo_B_L3L2.prod(), B, tap=b_tap, task_group=task_group)
                rt.drain(
                    fifo_C_L2L3.cons(), C, tap=c_taps[tile_row],
                    task_group=task_group, wait=True,
                )
                rt.finish_task_group(task_group)

        my_program = Program(iron.get_current_device(), rt)
        return my_program.resolve_program(SequentialPlacer())

    return matmul_iron
