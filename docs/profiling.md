# Profiling plan

The serial target is implemented; see [its timing scopes and API](serial.md).
Other backends remain planned targets.

## Independent executables

| Backend | Bazel executable target (serial available; others planned) | Typical profiler |
| --- | --- | --- |
| Serial | `//implementations/serial:serial` | Linux perf |
| pthreads | `//implementations/pthreads:pthreads` | Linux perf |
| OpenMP | `//implementations/openmp:openmp` | Linux perf |
| CUDA | `//implementations/cuda:cuda` | Nsight Systems / Nsight Compute |
| MPI | `//implementations/mpi:mpi` | perf per rank / an MPI-aware profiler |

Each executable should link its own solver and the shared utilities. CPU
executables should not link CUDA or MPI runtimes. Keep `-pthread` and `-fopenmp`
local to their respective targets. Mark CUDA and MPI executable/library targets
`manual` so default wildcard builds can stay usable on CPU-only machines.

## Measurement conventions

- Compare the same model parameters, path count, exercise dates, input data,
  numerical precision, and random seed across implementations.
- Validate numerical results against the serial reference before comparing
  speed. Agree on tolerances for Monte Carlo estimates and reductions.
- Separate input generation, path simulation, regression, backward induction,
  and total execution time. Record what each timer includes.
- Report end-to-end GPU time including transfers separately from kernel time.
  Synchronize GPU work before stopping host timers, or use CUDA events.
- For MPI, distinguish computation and communication; report the maximum
  elapsed time over ranks. Keep initialization and synchronization scopes
  explicit.
- Record warmup count, measured repetitions, worker/rank counts, compiler,
  toolkit/runtime versions, hardware, Git commit, and build configuration.
- Keep strong scaling (fixed total work) and weak scaling (fixed work per
  worker) results separate. Use optimized builds for performance comparisons.

## Commands

Serial profiling is available now:

```sh
bazel build --config=profile //implementations/serial:serial
perf stat -r 5 bazel-bin/implementations/serial/serial
perf record -g -o profiles/serial.data bazel-bin/implementations/serial/serial
```

Once CUDA and MPI executable targets exist:

```sh
bazel build --config=cuda-profile //implementations/cuda:cuda
nsys profile -o profiles/cuda bazel-bin/implementations/cuda/cuda

bazel build --config=profile //implementations/mpi:mpi
mpirun -np 4 bazel-bin/implementations/mpi/mpi
```

Build first, then profile the executable directly so compilation and Bazel
startup are excluded. The serial CLI accepts `--iterations` and `--warmup`;
see `--help` for model and simulation controls. MPI launcher placement will
be documented with its implementation. For multiple MPI nodes, ensure binaries
and compatible runtimes are available on each node.

## Static profiling benchmark

[`scripts/static_case.sh`](../scripts/static_case.sh) defines the shared
training-heavy benchmark parameters used across runs:

- Option: `--option put --spot 28 --strike 40 --rate 0.06 --dividend 0 --volatility 0.3 --maturity 2`
- Simulation: `--training-paths 2000000 --pricing-paths 50000 --steps 250 --seed 42`
- Harness: `--iterations 2 --warmup 0`

This configuration exercises backward induction (`TrainExercisePolicy`) and
least-squares regression (`FitQuadratic`) across 250 steps while keeping peak
resident memory near `3.83 GiB`. See [serial profile](serial-profile.md) for
measured timings and hotspot breakdowns.

### Local execution

Run [`scripts/profile_serial.sh`](../scripts/profile_serial.sh) to build with
`--config=profile`, record `perf` samples, and collect `/usr/bin/time -v` metrics:

```sh
./scripts/profile_serial.sh
```

If `kernel.perf_event_paranoid` is `4` on the host, lower it temporarily
(`sudo sysctl kernel.perf_event_paranoid=1`) before running `./scripts/profile_serial.sh`.
For Valgrind (`callgrind` / `cachegrind`),
use a smaller path count (for example `5000`–`50000` paths) because binary
instrumentation adds a 10–100x slowdown.

### Slurm execution (`fep`)

Compute nodes on `fep` (`haswell` partition, Rocky Linux 10.2) do not ship host
`g++` or `perf` binaries. Build the static executable and minimal `perf` container
image locally, transfer them to the cluster, and submit
[`scripts/slurm/serial_perf.sbatch`](../scripts/slurm/serial_perf.sbatch):

```sh
g++ -std=c++23 -O2 -DNDEBUG -g -fno-omit-frame-pointer -static -I. \
  implementations/serial/{main,cli,longstaff_schwartz,regression}.cc \
  common/option.cc -o results/serial-static

cp scripts/apptainer/perf.def /tmp/perf.def
sudo apptainer build /tmp/lsm-perf.sif /tmp/perf.def
sudo chown "$USER:$USER" /tmp/lsm-perf.sif
cp /tmp/lsm-perf.sif results/lsm-perf.sif
rm -f /tmp/perf.def /tmp/lsm-perf.sif

sbatch scripts/slurm/serial_perf.sbatch
```

Raw output belongs in `results/` and `profiles/`, both ignored by Git. Commit
small, curated comparison tables and methodology under `docs/` when useful.
