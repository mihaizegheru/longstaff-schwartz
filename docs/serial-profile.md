# Longstaff–Schwartz serial profile

Baseline timings and `perf` hotspot measurements for the serial implementation
using the training-heavy workload in [`scripts/static_case.sh`](../scripts/static_case.sh).

## Workload parameters

- **Option:** `--option put --spot 28 --strike 40 --rate 0.06 --dividend 0 --volatility 0.3 --maturity 2`
- **Simulation:** `--training-paths 2000000 --pricing-paths 50000 --steps 250 --seed 42`
- **Harness:** `--iterations 2 --warmup 0`

## Baseline timings

| Environment | CPU | Build and profiler | Mean / iter (ms) | Min / iter (ms) | Total (2 iters) | Peak RSS |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| Local workstation | Intel Core i7-1355U | Bazel `--config=profile`, `perf -e cycles` | 34,972.4 | 34,877.6 | 70.33 s | 3.83 GiB |
| Slurm (`haswell-wn29`) | Intel Xeon E5-2640 v3 @ 2.60 GHz | `g++ -O2 -DNDEBUG -g -fno-omit-frame-pointer -static`, `perf -e cpu-clock` | 57,839.9 | 57,788.6 | ~115.7 s | — |

### Numerical output (`seed=42`)

Both platforms produced identical results:

- **American put price:** `12.042557548480948`
- **Standard error:** `0.014564913475434619`
- **European reference price:** `9.8401097043577881`
- **Early exercise fraction:** `0.92822000000000005`

## Hotspot breakdown (`perf`)

The local run recorded hardware `cycles` (`6K` samples on `cpu_core`, `42` on `cpu_atom`).
The Slurm run recorded software `cpu-clock:u` inside Apptainer (`10,731` samples, `0` lost).

| Function / Stage | Local (`cycles`) | Slurm (`cpu-clock:u`) | Notes |
| --- | ---: | ---: | --- |
| `lsm::serial::TrainExercisePolicy` | 52.90% | 51.16% | Backward induction across 250 steps |
| `lsm::serial::internal::FitQuadratic` | 36.70% | 35.27% | Modified Gram–Schmidt QR (subset of `TrainExercisePolicy`) |
| `lsm::serial::internal::QuadraticModel::Predict` | — | 3.65% | Continuation prediction during training updates |
| `lsm::serial::SimulatePaths` | 28.20% | 33.89% | Direct call share (`normal_distribution`, `generate_canonical`, `exp`) |
| `__ieee754_log_fma` | — | 6.64% | Box-Muller logarithm calls under `PriceAmericanOption` |
| `__memset_avx2_unaligned_erms` | 13.56% | 0.62% | Zero-initialization of `PathMatrix` and `std::vector` buffers (plus `1.77%` inside `FitQuadratic`) |
| `lsm::Payoff` | — | 2.79% | Put payoff checks under `PriceAmericanOption` |
| `lsm::serial::EvaluatePolicy` | < 1.0% | < 1.0% | Forward evaluation across `50,000` pricing paths |

## Parallelization notes

1. **Backward induction and regression (`TrainExercisePolicy`, ~51–53%):**
   `FitQuadratic` allocates three `std::vector<double>` buffers (`q[0..2]`) on every step and performs multiple sequential passes over in-the-money samples. Reusing pre-allocated scratch buffers eliminates per-step allocations, and the QR dot products can be parallelized across samples with per-step reductions.
2. **Path simulation (`SimulatePaths`, ~28–34% plus math/allocation overhead):**
   Paths are independent across trajectories and can be partitioned across CPU threads, GPU threads, or distributed ranks using independent per-stream RNG state.

## Reproduction

```sh
# Local
./scripts/profile_serial.sh

# Slurm (haswell)
sbatch scripts/slurm/serial_perf.sbatch
```
