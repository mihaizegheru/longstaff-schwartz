# FPGA (Kria KR260 / Vitis HLS + XRT) Implementation

Vitis HLS C++ and XRT implementation of the Longstaff–Schwartz backend targeting
the AMD/Xilinx Kria KR260 (`xck26-sfvc784-2LV-c`, Zynq UltraScale+ MPSoC) at `200 MHz`.

## Architecture
- **PL kernel (`FitQuadraticKernel`):** Direct drop-in FPGA replacement for
  `implementations/serial/regression.cc::FitQuadratic`:
  1. **Pass 1 (`FindRange`):** 4-way partitioned `II=1` `min`/`max` over `stock_prices` (`z ∈ [-1, 1]`), precomputing `inv_scale = 1 / scale`.
  2. **Pass 2 (`AccumulateNormalEquations`):** 8-way partitioned `II=1` accumulation of the 3×3 normal equations ($X^T X$, $X^T y$) over two separate read-only AXI4-Master bundles (`gmem_x`, `gmem_y`).
  3. **3×3 Solver (`SolveLdlt`):** Scalar 3×3 LDLT factorization with rank-deficiency fallback (`degree 2 → 1 → 0`), writing one 64-byte `QuadraticModelData` struct (`gmem_out`).
- **Precision configuration (`hls/types.h`):** Uses `FP64` (`Real = double`, `Accum = double`) by default. Define `-DLSM_FPGA_USE_FP32_STORAGE` (and optionally `-DLSM_FPGA_USE_FP32_ACCUM`) for mixed-precision or `FP32` builds.
- **PS/XRT host (`xrt_regression.cc`, `longstaff_schwartz.cc`, `main.cc`):** Mirrors `implementations/serial/longstaff_schwartz.cc`, replacing `FitQuadratic` with `FpgaQuadraticFitter::FitBuffered`. In-the-money samples are written directly into pre-allocated kernel input buffers (CMA in `--mmio`, `xrt::bo` in `--xclbin`, host memory in `--emulate`). Outputs JSON matching `implementations/serial/` with per-stage timing breakdown.

## Vitis HLS Commands (Windows Host)

```powershell
# C-simulation (verifies against MGS QR reference)
.\implementations\fpga\scripts\run_hls.ps1 -Mode csim

# C-synthesis (prints timing, II, and XCK26 utilization summary)
.\implementations\fpga\scripts\run_hls.ps1 -Mode csynth

# RTL co-simulation (Verilog)
.\implementations\fpga\scripts\run_hls.ps1 -Mode cosim

# Export Vitis kernel .xo
.\implementations\fpga\scripts\run_hls.ps1 -Mode export

# Full Windows Vivado build (HLS IP + Block Design + Bitstream -> lsm-fpga.bit.bin + pl.dtsi)
.\implementations\fpga\scripts\run_hls.ps1 -Mode bitstream

# Mixed precision build (FP32 DDR storage + FP64 accumulators)
.\implementations\fpga\scripts\run_hls.ps1 -Mode csynth -Fp32Storage
```

## KR260 Deployment & Native Build

```powershell
# Inspect board memory, active xmutil overlays, and XRT status
.\implementations\fpga\scripts\deploy_kr260.ps1 -CheckBoard

# Sync helper scripts and shell.json to ubuntu@kria-kr260.lan
.\implementations\fpga\scripts\deploy_kr260.ps1 -SyncScriptsOnly

# Upload linked overlay artifacts (.xclbin/.bit.bin, .dtbo) and hot-load 'lsm-fpga'
.\implementations\fpga\scripts\deploy_kr260.ps1 -ArtifactsDir .\path\to\artifacts -LoadOverlay
```

On the KR260 (`ubuntu@kria-kr260.lan`):
```bash
# Compile native ARM64 serial baseline, XRT host binary, and kernel testbench (g++ 13.3.0)
~/lsm-fpga-deploy/scripts/build_host.sh ~/longstaff-schwartz

# Reload overlay manually
~/lsm-fpga-deploy/scripts/load_overlay.sh lsm-fpga

# Compare the kernel on the CPU (--emulate) against the PL (presets: quick | medium | large)
~/lsm-fpga-deploy/scripts/benchmark_compare.sh --preset quick
~/lsm-fpga-deploy/scripts/benchmark_compare.sh --preset large
```
