# FPGA Longstaff–Schwartz implementation (Kria KR260)

## Hardware and build setup

Benchmarks run on an AMD/Xilinx Kria KR260 (`xck26-sfvc784-2LV-c`) with
Ubuntu 24.04.5 LTS (kernel `6.8.0-1036-xilinx`, `g++ 13.3.0 -O3`, `3.8 GiB`
usable LPDDR4, `0 B` swap). The PL kernel is built with Vitis HLS and Vivado
2025.1.1 at 200 MHz. All arithmetic uses FP64.

The host talks to the PL through direct MMIO (`/dev/mem` at `0xA0000000`) and
coherent CMA buffers (`/dev/lsm_cma`) on 128-bit ZynqMP HP ports.

Every benchmark compares `lsm_fpga --emulate` (the kernel source compiled by
`g++ -O3` and run on one Cortex-A53 core) against `lsm_fpga --mmio` (the same
binary with the kernel on the PL). Prices must match between the two.

## Weekly plan

| Week | Change | On the PL after the change |
| :--- | :--- | :--- |
| 0 | `FitQuadraticKernel`: regression only | Least-squares fit per step |
| 1 | `TrainStepKernel`: whole backward-induction step | Discount, in-the-money fit, exercise update |
| 2 | Generate training paths on the PL | Path simulation and training |
| 3 | Only if week 2 needs a separate addition | |

Each week replaces the previous bitstream. The results of earlier weeks stay
below for comparison.

## Week 1: `TrainStepKernel`

### Design

In week 0 the PL only did the regression. The CPU still discounted the cash
flows, collected in-the-money samples, and applied the exercise rule, which was
`32%` of the PL run on `large`. `TrainStepKernel` moves the whole step to the
PL. It is launched once per time step and makes three `II=1` passes over all
paths:

1. Count in-the-money paths and find their price range (center and scale).
2. Accumulate the 3x3 normal equations over in-the-money paths, then solve them
   with LDLT (degree 2 -> 1 -> 0 fallback). Out-of-the-money paths add zero
   instead of being compacted out.
3. Compute the continuation value, apply the exercise rule, and write the new
   cash flows.

| Port | HP port | Data |
| :--- | :--- | :--- |
| `gmem_x` | `HP0` | price column `S_t` (read in all three passes) |
| `gmem_y` | `HP1` | cash flows in (read in passes 2 and 3) |
| `gmem_out` | `HP2` | cash flows out |
| `gmem_model` | `HP3` | the 64-byte model |

The model has its own port because sharing `gmem_out` would widen that port to
512 bits, and HLS cannot form bursts from 64-bit writes on a 512-bit port.

The cash flows stay in two CMA buffers that swap roles after every step, so the
CPU never touches them during training. The path matrix (`2.42 GB` on `large`)
does not fit in the `800 MiB` CMA pool, so the host copies one price column per
step into one of two CMA price buffers. It copies the next column while the PL
works on the current one. The host's training loop is now only this copy and
storing the returned model.

The testbench (`hls/train_step_tb.cc`, 11 cases) and
`tests/fpga_kernel_test.cc` check every output cash flow bit for bit against a
reference step built on the serial MGS QR fit, and all of them match. The
kernel computes the continuation value as `(c2 * z + c1) * z + c0` with
`z = (S - center) * inv_scale`, while serial divides by `scale` and uses `fma`.
A path exactly on the exercise boundary could therefore be decided differently,
but no tested case or preset has shown a difference.

### Synthesis

HLS estimates on `xck26-sfvc784-2LV-c` at 200 MHz:

- Estimated clock: `3.650 ns` (`274 MHz`)
- All three passes `II = 1`: `6,001,253` cycles (`30.0 ms`) per step at 2M paths
- `SolveLdlt`: at most `561` cycles (`2.8 us`)
- Resources: `98` DSP (`7%`), `32,569` LUT (`27%`), `31,450` FF (`13%`), `37` BRAM (`12%`)

These numbers are from the build with the model on `gmem_out`. Moving it to
its own port adds a small AXI adapter.

### Results

Pending: `benchmark_compare.sh` on the new bitstream. Presets and option
parameters are the same as in week 0 (see its benchmark setup below).

Measured so far with `--emulate` on the A53 (the CPU baseline of this week):

| Preset | Week 0 CPU `train_ms` | Week 1 CPU `train_ms` | Price |
| :--- | ---: | ---: | :--- |
| `quick` | 316.39 | 227.93 | same as serial |
| `medium` | 3,212.24 | 2,401.71 | same as week 0 |

The CPU baseline itself got about `1.35x` faster. The fused kernel does the
whole step in three streaming passes, while week 0 filtered into separate
buffers and then made two more passes.

## Week 0: `FitQuadraticKernel`

`FitQuadraticKernel` replaced `implementations/serial/regression.cc::FitQuadratic`.
It made two `II=1` passes over the in-the-money samples (4-way min/max
centering and scaling, then 8-way normal-equation accumulation) followed by a
3x3 LDLT solve. `stock_prices` used `HP0`, `targets` `HP1`, and the output
struct `HP2`.

Post-synthesis HLS estimates:

- Estimated clock: `3.650 ns` (`274 MHz` against the `5.0 ns` / `200 MHz` target)
- Streaming loops: `II = 1` on both `FindRange` and `AccumulateNormalEquations`
- Resource usage: `87` DSP (`6%`), `25,894` LUT (`22%`), `27,520` FF (`11%`), `8` BRAM (`2%`)

### Benchmark setup

All runs used `./implementations/fpga/scripts/kr260/benchmark_compare.sh` on an
American put (`spot=28`, `strike=40`, `rate=0.06`, `dividend=0`,
`volatility=0.3`, `maturity=2`, `seed=42`, `pricing_paths=50000`).

The baseline is `lsm_fpga --emulate` with `FitQuadraticKernel` on the CPU,
and the PL run is `lsm_fpga --mmio` with the same binary and parameters.

| Preset | Training paths x steps | Iterations | Warmup |
| :--- | :--- | ---: | ---: |
| `quick` | `50,000 x 50` | 2 | 1 |
| `medium` | `250,000 x 100` | 2 | 0 |
| `large` | `2,000,000 x 150` | 1 | 0 |

The training loop writes in-the-money samples straight into the kernel input
buffers (CMA in `--mmio`, host memory in `--emulate`) and then starts the
kernel, so there is no separate host-to-device copy.

### Results

#### End-to-end pricing

| Preset | CPU mean (ms) | PL mean (ms) | End-to-end speedup | `train_ms` speedup | CPU peak RSS (MiB) | PL peak RSS (MiB) | Price diff |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `quick` | 1,202.20 | 1,136.01 | 1.06x | 1.27x | 28.8 | 28.1 | `0.000e+00` |
| `medium` | 8,731.06 | 8,074.08 | 1.08x | 1.26x | 206.1 | 202.3 | `0.000e+00` |
| `large` | 94,605.37 | 86,643.19 | 1.09x | 1.26x | 2,357.6 | 2,327.0 | `0.000e+00` |

#### Stage breakdown (mean ms)

| Preset | Run | `simulate_train_ms` | `train_ms` | `kernel_ms` | `simulate_val_ms` | `evaluate_ms` |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `quick` | CPU | 421.11 | 316.39 | 76.40 | 421.35 | 43.35 |
| `quick` | PL | 421.19 | 249.06 | 21.93 | 421.61 | 43.88 |
| `medium` | CPU | 4,483.68 | 3,212.24 | 800.88 | 892.32 | 79.51 |
| `medium` | PL | 4,485.83 | 2,552.74 | 219.37 | 892.73 | 79.65 |
| `large` | CPU | 53,832.92 | 38,585.44 | 9,732.03 | 1,342.96 | 112.50 |
| `large` | PL | 53,823.64 | 30,640.74 | 2,634.51 | 1,339.10 | 112.28 |

`train_ms` includes `kernel_ms` and the CPU backward-induction work (filtering
in-the-money paths into the kernel buffers and updating cash flows). In the PL
run, `sync_to_device_ms` (the `dsb` barrier) and `sync_from_device_ms` (reading
the 64-byte result) are below `0.1 ms` in total on every preset.

#### Isolated kernel (`lsm_fit_bench`, removed in week 1)

`lsm_fit_bench` runs the kernel on the CPU and on the PL with identical
in-memory vectors, using `samples = 75% * training_paths` (the typical
in-the-money fraction for this put) and `calls = steps - 1`. Each call first
fills the input buffers, as the training loop does.

| Preset | Samples x calls | CPU fill (ms) | CPU kernel (ms) | PL fill (ms) | PL kernel (ms) | Kernel speedup | Fill + kernel speedup | Max coeff diff |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `quick` | `37,500 x 49` | 12.18 | 64.04 | 8.40 | 18.63 | 3.44x | 2.82x | `3.621e-15` |
| `medium` | `187,500 x 99` | 162.15 | 677.18 | 204.96 | 186.31 | 3.63x | 2.14x | `3.157e-15` |
| `large` | `1,500,000 x 149` | 2,141.17 | 8,361.66 | 2,700.89 | 2,235.88 | 3.74x | 2.13x | `6.698e-16` |

### Observations

**Numerical agreement.** The PL and CPU runs produce the same option price on
every preset. Coefficients differ by at most `3.6e-15`, which comes from
floating-point operation order in the synthesized datapath. Centering and
scaling spot prices into `[-1, 1]` before forming normal equations keeps the
3x3 system well-conditioned in FP64.

**Kernel speedup.** The PL runs the kernel `3.4x` to `3.7x` faster than the
A53. It streams at a steady `10.00 ns/sample` (two `II=1` passes at 200 MHz,
the theoretical rate), while the CPU kernel slows down once the vectors no
longer fit in the 1 MiB L2 cache. Including the buffer fill, the speedup is
`2.1x` to `2.8x`. Writing into uncached CMA costs `26%` more than writing into
host memory on `medium` and `large`; on `quick` the CMA writes are faster.

**End-to-end speedup.** Moving the kernel to the PL makes the full pricing run
`1.06x` to `1.09x` faster (`94.6 s` to `86.6 s` on `large`). The kernel is only
`3%` of the PL run. Training path simulation takes `62%` (`53.8 s`) and the
backward-induction bookkeeping takes `32%` (`28.0 s`), both on the CPU. Even a
kernel that took no time would give at most `1.13x` on `large`. Further
end-to-end gains need path simulation or the backward-induction loop on the PL.

**Removing the CMA copy.** An earlier version built the in-the-money samples in
`std::vector` and copied them into CMA before each call. On `large` that copy
took `2,989.50 ms`, about as long as the kernel. Writing directly into CMA cut
the PL `train_ms` from `37,188.27 ms` to `30,640.74 ms` and the total from
`93,260.72 ms` to `86,643.19 ms`. The saving exceeds the copy time because the
filtering loop also no longer goes through `push_back`.

**Memory footprint.** The PL run uses slightly less peak memory than the CPU
run (`2,327.0 MiB` vs. `2,357.6 MiB` on `large`) because its input buffers come
from the CMA pool instead of the process heap.

### Relation to the serial backend

The kernel uses a different algorithm from `implementations/serial`
(two-pass normal equations and 3x3 LDLT instead of modified Gram–Schmidt QR),
so it is not compared against serial above. For reference, an earlier
`lsm_fit_bench` session on the same board measured the CPU build of the kernel
at `6.0x` (`quick`), `6.9x` (`medium`), and `6.7x` (`large`) faster than
`serial::FitQuadratic`, with identical option prices.
