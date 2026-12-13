# FPGA (Kria KR260 / Vitis HLS) Implementation

Vitis HLS C++ implementation of the Longstaff–Schwartz backend targeting
the AMD/Xilinx Kria KR260 (`xck26-sfvc784-2LV-c`, Zynq UltraScale+ MPSoC) at `200 MHz`.

## Architecture
- **PL kernel (`TrainStepKernel`, `hls/train_step_kernel.cc`):** One backward-induction step of `TrainExercisePolicy`, launched once per time step. Three `II=1` passes over all paths:
  1. **`FindItmRange`:** counts in-the-money paths and takes the 4-way partitioned `min`/`max` of their prices (`z ∈ [-1, 1]`, `inv_scale = 1 / scale`).
  2. **`AccumulateNormalEquations` + `SolveLdlt`:** 8-way partitioned accumulation of the 3×3 normal equations over in-the-money paths, then a 3×3 LDLT solve with rank-deficiency fallback (`degree 2 → 1 → 0`).
  3. **`UpdateCashFlows`:** continuation value, exercise rule, and the new cash flows.
  Ports: `gmem_x` (prices, HP0), `gmem_y` (cash flows in, HP1), `gmem_out` (cash flows out, HP2), `gmem_model` (the 64-byte `QuadraticModelData`, HP3).
- **Precision configuration (`hls/types.h`):** Uses `FP64` (`Real = double`, `Accum = double`) by default. Define `-DLSM_FPGA_USE_FP32_STORAGE` (and optionally `-DLSM_FPGA_USE_FP32_ACCUM`) for mixed-precision or `FP32` builds.
- **Host (`step_runner.cc`, `longstaff_schwartz.cc`, `main.cc`):** Mirrors `implementations/serial/longstaff_schwartz.cc`. `TrainStepRunner` keeps the cash flows in two CMA buffers that swap after each step and copies the next price column into a second CMA buffer while the PL runs. `--emulate` runs the same kernel source on the CPU. Outputs JSON matching `implementations/serial/` with per-stage timings.

## Vitis HLS Commands (Windows Host)

```powershell
# C-simulation (verifies against the serial step with an MGS QR fit)
.\implementations\fpga\scripts\run_hls.ps1 -Mode csim

# C-synthesis (prints timing, II, XCK26 utilization, and AXI4-Lite register offsets)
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

# Upload overlay artifacts (.bit.bin, .dtbo) and hot-load 'lsm-fpga'
.\implementations\fpga\scripts\deploy_kr260.ps1 -ArtifactsDir .\path\to\artifacts -LoadOverlay
```

On the KR260 (`ubuntu@kria-kr260.lan`):
```bash
# Compile serial baseline, host binary, kernel testbench, step benchmark, and lsm_cma.ko (g++ 13.3.0)
~/lsm-fpga-deploy/scripts/build_host.sh ~/longstaff-schwartz

# Reload overlay manually
~/lsm-fpga-deploy/scripts/load_overlay.sh lsm-fpga

# Compare the kernel on the CPU (--emulate) against the PL (presets: quick | medium | large)
~/lsm-fpga-deploy/scripts/benchmark_compare.sh --preset quick
~/lsm-fpga-deploy/scripts/benchmark_compare.sh --preset large
```
