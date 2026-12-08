# FPGA Longstaff–Schwartz implementation (Kria KR260)

## Hardware and build setup

Benchmarks were run on an AMD/Xilinx Kria KR260 (`xck26-sfvc784-2LV-c`) running
Ubuntu 24.04.5 LTS (kernel `6.8.0-1036-xilinx`, `g++ 13.3.0 -O3`, `3.8 GiB`
usable LPDDR4, `0 B` swap).

The PL accelerator (`FitQuadraticKernel`, built with Vitis HLS and Vivado
2025.1.1 at 200 MHz) replaces `implementations/serial/regression.cc::FitQuadratic`.
It runs two `II=1` streaming passes over in-the-money samples (4-way min/max
centering and scaling, then 8-way normal-equation accumulation) followed by a
3x3 LDLT solve with automatic degree 2 -> 1 -> 0 fallback. All arithmetic uses
FP64 by default.

Host-to-PL communication uses direct MMIO (`/dev/mem` at `0xA0000000`) and
coherent CMA buffers (`/dev/lsm_cma`) connected over three 128-bit ZynqMP HP
ports (`HP0` for `stock_prices`, `HP1` for `targets`, `HP2` for the 64-byte
output struct).

Post-synthesis HLS estimates on `xck26-sfvc784-2LV-c`:

- Estimated clock: `3.650 ns` (`274 MHz` against the `5.0 ns` / `200 MHz` target)
- Streaming loops: `II = 1` on both `FindRange` and `AccumulateNormalEquations`
- Resource usage: `87` DSP (`6%`), `25,894` LUT (`22%`), `27,520` FF (`11%`), `8` BRAM (`2%`)

## Benchmark results

All runs used `./implementations/fpga/scripts/kr260/benchmark_compare.sh` in
`mmio` mode on an American put (`spot=28`, `strike=40`, `rate=0.06`,
`dividend=0`, `volatility=0.3`, `maturity=2`, `seed=42`, `pricing_paths=50000`).

### End-to-end pricing (`lsm_serial` vs. `lsm_fpga`)

| Preset | Training paths x steps | Serial mean (ms) | FPGA mean (ms) | End-to-end speedup | Serial peak RSS (MiB) | FPGA peak RSS (MiB) | Price diff |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `quick` | `50,000 x 50` | 1,585.00 | 1,182.44 | 1.34x | 25.2 | 28.8 | `0.000e+00` |
| `medium` | `250,000 x 100` | 14,135.20 | 8,617.80 | 1.64x | 208.5 | 206.1 | `0.000e+00` |
| `large` | `2,000,000 x 150` | 161,845.82 | 93,260.72 | 1.74x | 2,398.5 | 2,357.6 | `0.000e+00` |

### FPGA stage breakdown (mean ms)

| Preset | `simulate_train_ms` | `train_ms` | `sync_to_device_ms` | `kernel_ms` | `sync_from_device_ms` | `simulate_val_ms` | `evaluate_ms` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `quick` | 420.94 | 297.22 | 18.91 | 21.94 | 0.03 | 420.97 | 43.01 |
| `medium` | 4,487.12 | 3,093.71 | 249.30 | 219.41 | 0.07 | 893.24 | 79.26 |
| `large` | 53,886.67 | 37,188.27 | 2,989.50 | 2,634.58 | 0.12 | 1,341.26 | 110.64 |

`train_ms` includes `sync_to_device_ms`, `kernel_ms`, `sync_from_device_ms`,
and the CPU backward-induction bookkeeping (filtering in-the-money paths and
updating cash flows).

### Isolated regression (`serial::FitQuadratic` vs. `FpgaQuadraticFitter::Fit`)

`lsm_fit_bench` runs both implementations on identical in-memory vectors with
`samples = 75% * training_paths` (matching the typical in-the-money fraction
for this put) and `calls = steps - 1`.

| Preset | Samples x calls | Serial `FitQuadratic` (ms) | PL kernel only (ms) | Pure PL speedup | PL + CMA sync (ms) | With-sync speedup | Max coeff diff |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `quick` | `37,500 x 49` | 372.75 | 18.63 | 20.01x | 26.73 | 13.94x | `1.599e-13` |
| `medium` | `187,500 x 99` | 4,655.34 | 186.25 | 25.00x | 397.17 | 11.72x | `3.553e-13` |
| `large` | `1,500,000 x 149` | 56,146.57 | 2,235.93 | 25.11x | 4,910.14 | 11.43x | `3.464e-13` |

## Observations

**Numerical agreement.** All three presets produce the exact same option price
as the serial modified Gram–Schmidt QR implementation (`0.000e+00` price
difference), with maximum polynomial coefficient differences around `1.6e-13`
to `3.6e-13`. Centering and scaling spot prices into `[-1, 1]` before forming
normal equations keeps the 3x3 system well-conditioned in FP64.

**Isolated kernel scaling.** Pure PL speedup rises from `20.01x` on `quick` to
`25.00x` on `medium` and plateaus at `25.11x` on `large`. The jump between
`quick` and `medium` comes from the Cortex-A53's 1 MiB L2 cache: at 37,500
samples, each 300 KiB vector in serial MGS QR mostly fits in L2, whereas at
187,500 samples (`1.5 MiB` per vector) and above, the serial passes spill to
LPDDR4. The PL has no L2 cache and streams straight from DDR at a steady
`10.00 ns/sample` (`100M` samples/s across 2 passes at 200 MHz, matching the
theoretical `II=1` throughput). Including the CPU-to-CMA copy (`sync_to_device_ms`),
drop-in regression speedup settles at `11.4x` to `13.9x`.

**End-to-end scaling.** Overall speedup grows from `1.34x` (`quick`) to `1.64x`
(`medium`) and `1.74x` (`large`, cutting total runtime from `161.8 s` to
`93.3 s`). On `quick`, valuation path simulation (`50k` paths) takes as long as
training simulation, reducing the share of regression time. On `large`, training
dominates, and further end-to-end gains are bounded by the remaining CPU stages:
training path generation (`53.9 s`) and backward-induction vector updates
(`~31.6 s`).

**Memory footprint.** On `medium` and `large`, `lsm_fpga` uses slightly less
peak memory than `lsm_serial` (`2,357.6 MiB` vs. `2,398.5 MiB` on `large`),
since the FPGA accumulates normal equations in constant on-chip registers
rather than allocating three `O(N)` orthogonalization vectors on the heap.
