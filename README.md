# Longstaff–Schwartz

C++23 project for separately profiling serial, pthreads, OpenMP,
CUDA, and MPI implementations of the Longstaff–Schwartz algorithm.

The serial and pthreads implementations price single-asset American puts and
calls with Longstaff–Schwartz Monte Carlo. OpenMP, CUDA, and MPI directories
remain scaffolds.

## Serial pricing

```sh
bazel run --config=release //:serial
bazel run --config=release //:serial -- --option call --spot 40 --dividend 0.1
bazel run --config=release //:serial -- --training-paths 100000 --pricing-paths 100000 --steps 100 --seed 42
bazel test --config=release //tests/...
```

Use `--help` for all flags. Each run prints one JSON object with the parameters,
price, standard error, maturity-only European estimate, early exercise fraction,
and timing. `--iterations N --warmup N` repeats complete valuations with the same
seed; warmups and output are excluded from the reported timings.

The model uses exact risk-neutral geometric Brownian motion, constant interest
and continuous dividend rates, and double precision. Early exercise is allowed
at time zero and on an equally spaced grid, so this is a Bermudan approximation
to continuous American exercise. It does not model discrete dividend payments.

The policy is fitted on training paths using in-the-money quadratic regression,
then evaluated on an independent pseudorandom stream. Rank-deficient regressions
fall back to a linear or constant fit. Non-dividend calls with nonnegative rates
are held to maturity. The reported standard error measures valuation sampling
error conditional on the trained policy; it excludes policy-fitting and grid
approximation error. See [serial design](docs/serial.md) for the API and tests.

## Layout

```text
common/                     Shared model definitions, data, and I/O
implementations/
  serial/                   Serial reference implementation
  pthreads/                 POSIX threads implementation
  openmp/                   OpenMP implementation
  cuda/                     CUDA C++ implementation (.cu/.cuh)
  mpi/                      Distributed MPI implementation
tests/                      GoogleTest numerical, API, and CLI tests
scripts/                    Editor setup and Apptainer/Slurm profiling tools
docs/                       Profiling and team conventions
results/                    Local benchmark results (ignored by Git)
profiles/                   Local profiler output (ignored by Git)
```

Each implementation has its own Bazel package. Keep execution-specific code
and flags in that package. Share model parameters, data formats, and validation
utilities through `common/`; each backend has its own executable when implemented.

## Build setup

Install [Bazelisk](https://github.com/bazelbuild/bazelisk#installation), which
reads `.bazelversion` and selects Bazel **8.4.2**. The module pins `rules_cc`
and [rules_cuda](https://github.com/bazel-contrib/rules_cuda/tree/v0.3.0).
The first Bazel invocation needs internet access to fetch dependencies.

Build and test:

```sh
bazel build //...
bazel build --config=profile //...
bazel test --config=debug //tests/...
```

The executables are `bazel-bin/implementations/serial/serial` and
`bazel-bin/implementations/pthreads/pthreads`. CUDA, MPI, and OpenMP do not have
runnable targets yet.

Available configurations:

| Configuration | Purpose |
| --- | --- |
| `--config=debug` | Debug build |
| `--config=release` | Optimized build |
| `--config=profile` | Optimized build with debug symbols and frame pointers |
| `--config=gprof` | Profiling build instrumented with GNU `-pg` (serial only) |
| `--config=sanitize` | Debug build with address and undefined-behavior sanitizers |
| `--config=cuda` | Enable CUDA rules when GPU targets are added |
| `--config=cuda-profile` | Profiling build with CUDA source line information |

The host toolchain convention is Linux with GCC 13 or newer and C++23.
The serial backend uses only the standard library at runtime; tests use
GoogleTest. Source naming and header guards follow Google C++ style. Formatting
uses a Google-based profile with four-space indentation, expanded statements,
and blank lines between logical steps to match the project's preferred spacing.
C++23 is explicitly selected for this project. Modern APIs include
`std::expected`, `std::span`, and ranges. Run clang-format 18 with `.clang-format`
before committing source changes. Future OpenMP work will need its runtime.
CUDA will additionally need a supported
NVIDIA toolkit, compatible host compiler, and GPU for execution. MPI will need
the team's selected MPI development package and launcher; system MPI integration
is deferred until that implementation is added.

For machine-specific paths and GPU architectures, copy
`.bazelrc.local.example` to `.bazelrc.local`. Do not commit local paths.

## Editor setup

For clangd, generate the compiler configuration after installing Bazel:

```sh
python3 scripts/refresh_compile_commands.py
```

Use clangd 21 with the current GCC 13 toolchain, then restart the language server.
See [editor setup](docs/editor-setup.md) for VS Code settings and troubleshooting
missing includes or C++23 types highlighted as errors.

## Cluster profiling

From a checkout on the university FEP, submit a profiling job with:

```sh
python3 scripts/profile_cluster.py --backend serial --cpus-per-task 1
python3 scripts/profile_cluster.py --backend pthreads --cpus-per-task 8 --mem 4G --time 00:10:00 --hint nomultithread -- --training-paths 100000 --pricing-paths 100000 --steps 50 --iterations 5 --seed 42
```

Use `--dry-run` to preview a job locally without submitting anything. The script
requests one Slurm task on `haswell`, builds and runs inside Apptainer on a
compute node, and saves logs and profiles under `profiles/`. For pthreads,
`--cpus-per-task 8` also selects eight worker threads. A plain run and a smaller
Callgrind run are enabled by default; `--profilers` selects other tools.

See [cluster profiling](docs/profiling.md#university-cluster) for image/toolchain
requirements, profiler selection, resource flags, and output files.

## Collaboration

Use short-lived feature branches and pull requests into `main`, for example
`feature/serial-reference`, `feature/openmp`, and `feature/cuda`.
Three contributors can work in separate backend directories, coordinating
changes to `common/`, `MODULE.bazel`, and the root build settings.

See [team conventions](docs/team.md) and the
[profiling plan](docs/profiling.md). GitHub Actions validates the scaffold on
pushes and pull requests, runs serial tests in debug and release, and checks
C++ formatting. GPU/MPI jobs will be added alongside their implementations.
