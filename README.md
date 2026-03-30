# npupy — Spatial Template System for AMD Ryzen AI NPU

A thin automation layer on top of AMD's IRON/MLIR-AIE toolchain that maps
high-level array operation specifications to parameterized NPU programs,
compiles them for the Ryzen AI XDNA NPU, runs them on real hardware, and
verifies correctness against NumPy.

## Prerequisites

### Hardware
- AMD Ryzen AI CPU with XDNA NPU (tested on Ryzen AI 7 350, Krackan Point)
- Linux kernel **7.0+** (required for firmware protocol 7 support)

### System packages

Install XRT (Xilinx Runtime) and its NPU plugin. On Arch/CachyOS:

```bash
sudo pacman -S xrt xrt-plugin-amdxdna
```

Verify the NPU is detected:

```bash
xrt-smi examine
```

You should see a device like `RyzenAI-npu6` listed.

### Firmware

The NPU requires firmware with **protocol major 7**. Check your firmware version in `xrt-smi examine` output — it should be `1.1.2.64` or newer, not `1.0.0.63`.

If you have the wrong firmware, see [Gentoo AMDXDNA wiki](https://wiki.gentoo.org/wiki/User:Lockal/AMDXDNA) for details on installing the development firmware from the `amd-ipu-staging` branch of the DRM firmware repo.

## Setup

### 1. Create a virtual environment and install dependencies

```bash
python3 -m venv .venv
source .venv/bin/activate  # bash/zsh
# or: source .venv/bin/activate.fish  # fish
```

### 2. Install MLIR-AIE (IRON) and the Peano compiler

```bash
pip install mlir_aie -f https://github.com/Xilinx/mlir-aie/releases/expanded_assets/latest-wheels-3
pip install llvm-aie -f https://github.com/Xilinx/llvm-aie/releases/expanded_assets/nightly
```

### 3. Symlink pyxrt into the venv

The `pyxrt` module is installed system-wide by the `xrt` package but isn't visible inside the venv. Symlink it:

```bash
ln -s /usr/lib/python3.*/site-packages/pyxrt.cpython-*.so .venv/lib/python3.*/site-packages/
```

### 4. Install npupy in development mode

```bash
pip install -e ".[dev]"
```

### 5. Verify the toolchain

```bash
python -c "import aie.iron; import pyxrt; print('Toolchain OK')"
```

## Running

All commands below assume the venv is activated and `.venv/bin` is in `PATH`:

```bash
source .venv/bin/activate
export PATH="$(pwd)/.venv/bin:$PATH"
```

### Demo

Runs the success-criteria demo — several matmul sizes on real NPU hardware, verified against NumPy:

```bash
python scripts/demo.py
```

Expected output:

```
PASS | 64x64x64 int16 | tile=64x64x64 | npu=0.3ms | cpu=0.1ms | max_err=0
PASS | 128x128x128 int16 | tile=64x64x64 | npu=0.4ms | cpu=1.5ms | max_err=0
PASS | 256x256x256 int16 | tile=64x64x64 | npu=0.9ms | cpu=14.4ms | max_err=0
PASS | 512x512x512 int16 | tile=64x64x64 | npu=3.0ms | cpu=81.5ms | max_err=0
...
All tests PASSED
```

The first run of each size includes JIT compilation time (~100–200ms). Subsequent runs use cached binaries in `~/.npu/cache/`.

### Benchmark sweep

Runs all supported (region, config) combinations with warmup + 10 measured iterations, writes JSONL results:

```bash
python scripts/run_benchmark.py
```

Results are written to `results/benchmark.jsonl`.

### Tests

```bash
python -m pytest tests/ -v
```

The test suite includes:
- **Unit tests** (no hardware needed): Region validation, Template matching, config space, CPU shadow path, verifier
- **NPU tests** (hardware required): Real matmul execution at 512x512, parameterization across sizes 64–512

## Project structure

```
npupy/
├── regions/          Region dataclass (op, shapes, dtype)
├── templates/        Template protocol + SingleCoreMatmulTemplate
├── runtime/          CpuRunner (NumPy baseline) + NpuRunner (real NPU)
├── verify/           Correctness checker (exact match for int16)
├── benchmarks/       Benchmark sweep with JSONL output
└── kernels/          C++ AIE kernel source (aie_api intrinsics)
scripts/
├── demo.py           Success criteria demo
└── run_benchmark.py  Full benchmark sweep
tests/                27 tests
results/              Benchmark output (JSONL)
```

## Supported configurations

| Parameter | Values |
|-----------|--------|
| Operation | matmul |
| dtype | int16 |
| Tile size | 64×64×64 |
| Problem sizes | Any (M, K, N) divisible by 64, up to 512 on single core |
| Hardware | XDNA 2 / AIE2P (single core) |

## Known limitations

- **Single core only** — sizes above 512×512 overflow AIE program memory. Multi-core template would fix this.
- **tile=32 not yet working** — C++ kernel needs tuning for smaller tiles.
- **int16 only** — float32/bfloat16 require different `aie::mmul` specializations.
- **Kernel 7.0+ required** — kernel 6.19 rejects the protocol 7 firmware that MLIR-AIE needs.
