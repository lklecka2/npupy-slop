# NPU Spatial Template System — ECE511 Project

## What this project is

A thin automation layer on top of AMD's IRON/MLIR-AIE toolchain that maps
high-level array operation specifications to parameterized NPU programs,
compiles them for the Ryzen AI XDNA NPU, runs them on real hardware, and
verifies correctness against NumPy.

The research contribution is the **template abstraction**: a Region spec goes
in, a verified NPU execution comes out, with the template handling all
IRON program generation, tiling, and data movement configuration.

## Hardware and toolchain (verified on this machine)

| Component | Status |
|---|---|
| CPU | AMD Ryzen AI 7 350 (Krackan Point) |
| NPU | XDNA 2 / AIE2P at `64:00.1`, 50 TOPS |
| Kernel driver | `amdxdna` 0.6.0, loaded, `/dev/accel/accel0` accessible |
| XRT | `xrt` + `xrt-plugin-amdxdna` 2.21.75 installed via pacman |
| xclbinutil | `/usr/sbin/xclbinutil` |
| MLIR-AIE source | Cloned at `./mlir-aie/` |
| MLIR-AIE Python (`mlir_aie`) | **Not yet installed** — install via `pip install mlir_aie -f https://github.com/Xilinx/mlir-aie/releases/expanded_assets/latest-wheels-3` |
| Peano compiler (`llvm-aie`) | **Not yet installed** — install via `pip install llvm-aie -f https://github.com/Xilinx/llvm-aie/releases/expanded_assets/nightly` |
| Python | 3.14.3 (wheels exist for 3.14; fall back to 3.12 venv if issues) |
| Vitis license | **Not needed** — Peano is the open-source LLVM backend for AIE2/AIE2P |

## How IRON actually works (ground truth for all design decisions)

The reference implementation is at `./mlir-aie/programming_examples/getting_started/03_matrix_multiplication_single_core/`. Study it before changing anything.

The compilation flow:

1. **Python IRON program** defines ObjectFIFOs (data movement), a Worker (compute dispatch), and a Runtime (host-device sequencing)
2. **`@iron.jit()` decorator** compiles: Python → MLIR-AIE IR → Peano → `.xclbin`
3. **C++ AIE kernel** (linked via `ExternalFunction`) runs on the AIE core using `aie_api/aie.hpp` intrinsics
4. **XRT runtime** submits xclbin to NPU, manages DMA transfers
5. **`iron.jit` caches** compiled binaries in `~/.iron/cache/` automatically

### Hardware constraints that affect design

- **AIE2P int16 MMUL intrinsic**: `r=8, s=2, t=8` — these are fixed by hardware
- **Tile sizes (m, k, n)** must be multiples of intrinsic sizes: m % r == 0, k % s == 0, n % t == 0
- **Problem sizes (M, K, N)** must be multiples of tile sizes
- **Minimum practical tile**: 64×64 (the example default); smaller works but less efficient
- **The C++ kernel is tightly coupled to tile sizes** — different tile sizes may need different kernel instantiations or a templated kernel
- **Supported dtypes**: int16 is proven; int8, bfloat16, float32 depend on `aie::mmul` specializations available on AIE2P

### What "parameterized template" means concretely

A template is a **parameterized IRON Python function** plus a **matching C++ AIE kernel**. Given (M, K, N, dtype, tile_m, tile_k, tile_n), the template:
- Constructs ObjectFIFOs with correct shapes and tiling transforms
- Wires up the C++ kernel with matching tile dimensions
- Builds the Runtime sequence for host-device data movement
- Returns a compilable IRON Program

This is NOT source-file-with-placeholders string templating. It is programmatic
construction of the IRON Python objects with the right parameters.

## Architecture

```
Region(op, shapes, dtype)
    │
    ▼
Template.match(region) → bool
Template.config_space(region) → [Config(tile_m, tile_k, tile_n, ...)]
    │
    ▼
Template.lower(region, config) → IRON Python function (callable)
    │
    ▼
Runner.run(iron_fn, inputs) → Result(output, timings, status)
    │
    ▼
Verifier.check(npu_output, cpu_reference) → CorrectnessReport
Benchmarker.measure(runner, region, config, n_runs) → TimingReport
```

### Components

**`npupy/regions/`** — Region dataclass: op kind, shapes, dtype. Validates constraints. Serializes to JSON for logging. MVP: matmul only.

**`npupy/templates/`** — Template protocol: `match()`, `config_space()`, `lower()`. MVP: one template (`SingleCoreMatmul`) that generates IRON programs parameterized by tile size. Config space: a small set of tile sizes that divide the problem dimensions and satisfy AIE2P intrinsic constraints.

**`npupy/runtime/`** — Thin wrapper around `iron.jit()`. Allocates NPU buffers via `iron.randint`/`iron.zeros`, calls the JIT-compiled function, reads results back. Records compile and execution wall-clock times. IRON's built-in cache handles artifact reuse.

**`npupy/verify/`** — Compares NPU output to `np.matmul` reference. Records max absolute error, max relative error, pass/fail. For int16: exact match (no floating-point tolerance needed). Writes results to JSONL.

**`npupy/benchmarks/`** — Runs each (region, config) with warmup + N measured iterations. Records median/min/max timings. Writes JSONL benchmark table.

**`npupy/kernels/`** — C++ AIE kernel source files. Start with the existing `matrix_multiplication.cc` from the mlir-aie example, parameterized for tile dimensions.

## Build order (convergent path)

### Phase 0: Toolchain bootstrap
- Create Python venv, install `mlir_aie` and `llvm-aie`
- Run `xrt-smi examine` to verify NPU is recognized
- Run the `00_memcpy` example to prove end-to-end hardware path works
- Run the `03_matrix_multiplication_single_core` example unmodified
- **Gate**: if this doesn't work, debug toolchain before writing any project code

### Phase 1: Skeleton + CPU shadow
- Scaffold `npupy/` package with Region, Template protocol, Runner interface, Verifier
- Implement `CpuRunner` that executes regions via NumPy (no hardware)
- End-to-end: Region → Template.match → Template.lower (returns NumPy lambda) → CpuRunner → Verifier
- **Gate**: `python -m pytest` passes, one fake matmul verified against NumPy

### Phase 2: Real NPU single-core matmul
- Implement `SingleCoreMatmulTemplate.lower()` that constructs an actual IRON program
  - Start by adapting the `03_matrix_multiplication_single_core` example into a function parameterized by (M, K, N, m, k, n, dtype)
  - Include the C++ kernel from the example (or adapt it)
- Implement `NpuRunner` that calls the IRON JIT function with NPU-allocated buffers
- Run one fixed case: 512×512 int16 (the known-good example config)
- **Gate**: NPU output exactly matches NumPy for 512×512 int16

### Phase 3: Parameterization
- Test multiple problem sizes: 128×128, 256×256, 512×512, 1024×1024
- Test non-square: 256×512×128, etc.
- Test multiple tile sizes from config_space (64×64, 32×32 if kernel supports it)
- **Gate**: all supported (M, K, N, tile) combinations pass correctness

### Phase 4: Benchmarking
- Add timing instrumentation to NpuRunner (compile_ms, run_ms, transfer_ms)
- Add CpuRunner timing for baseline
- Implement benchmark sweep: iterate over shape ladder × config space
- Generate JSONL results table and summary statistics
- **Gate**: reproducible benchmark table with median timings across 10+ runs

### Phase 5: Stretch goals (post-MVP, only if Phase 4 is solid)
- Multi-core matmul template (use `whole_array` example as reference)
- Additional dtype (bfloat16 or int8)
- Fused matmul+add or matmul+relu
- Simple DSE: auto-select best config from config_space by benchmarking each

## Constraints and non-goals

**Do not build**:
- NumPy interception / tracing / monkey-patching
- General graph IR or fusion engine
- Learned heuristics or RL-based DSE
- Multi-OS portability
- NPBench integration
- Theoretical cost models
- MLIR generation from scratch (use IRON Python API)

**Do not generate MLIR/MLIR-AIE text directly**. Use IRON's Python API to construct programs programmatically. IRON handles the MLIR lowering internally.

**Do not hardcode paths**. Use `os.path.dirname(__file__)` for kernel source paths, environment variables or config for toolchain paths.

**All NPU outputs must be verified against NumPy**. An unverified hardware run is not a valid result.

## Key files in mlir-aie to reference

- `programming_examples/getting_started/03_matrix_multiplication_single_core/matrix_multiplication_single_core.py` — single-core matmul IRON program
- `programming_examples/getting_started/03_matrix_multiplication_single_core/matrix_multiplication.cc` — C++ AIE kernel for int16 matmul
- `programming_examples/basic/matrix_multiplication/whole_array/` — multi-core matmul
- `programming_examples/getting_started/00_memcpy/` — simplest end-to-end example
- `programming_examples/getting_started/01_SAXPY/` — simple compute example

## Success criteria

The demo: user specifies `Region(op="matmul", lhs_shape=(512,512), rhs_shape=(512,512), dtype="int16")`. System selects `SingleCoreMatmulTemplate`, enumerates configs, lowers to IRON, compiles, runs on NPU, prints:

```
PASS | 512x512x512 int16 | tile=64x64x64 | npu=X.Xms | cpu=X.Xms | max_err=0
```
