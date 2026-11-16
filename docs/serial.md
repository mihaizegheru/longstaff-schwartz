# Serial Longstaff–Schwartz implementation

## Algorithm

The reference backend prices a single-asset American put or call under
risk-neutral geometric Brownian motion:

```text
S(t + dt) = S(t) * exp((r - q - sigma^2 / 2) * dt + sigma * sqrt(dt) * Z)
```

`r` and `q` are constant continuously compounded interest and dividend rates;
`Z` is a standard normal draw. Simulation uses exact GBM transitions. Exercise
dates are equally spaced, including time zero and maturity. More dates refine
the Bermudan approximation to an American option.

Training proceeds backward. At each date, realized cash flows from the current
future exercise policy are discounted one period. Only in-the-money paths enter
the regression. A quadratic polynomial estimates continuation value as a
function of spot; exercise replaces the cash flow when intrinsic value is at
least the nonnegative fitted continuation value. Earlier regressions use these
realized cash flows, never the fitted values themselves.

Regression centers and scales spots and solves the three-column least-squares
problem using modified Gram–Schmidt QR with reorthogonalization. It avoids normal
equations and drops dependent polynomial columns, allowing linear and constant
fits for small or degenerate samples. A date with no in-the-money training paths
has no fitted rule and is skipped during valuation.

The time-zero exercise decision also uses the training sample. A separate
valuation stream follows the fixed policy forward and exercises at most once.
It averages discounted payoffs, including zero payoffs, and computes a sample
standard error with Welford's algorithm. It does not maximize the valuation mean
against intrinsic or European sample prices, which would reuse future sample
information. Consequently, a small or poorly trained sample can give an estimate
below those reference values; the estimate is not an exact American price or a
guaranteed sample-wise bound.

Calls with nonpositive continuous dividend yield and nonnegative interest rates
are held to maturity, avoiding spurious early exercise. Dividend-paying calls
and calls with negative rates use the fitted exercise policy. Expired options
return intrinsic value directly. Zero volatility, zero spot, negative rates,
and rank-deficient training samples are supported.

The method follows [Longstaff and Schwartz (2001), sections 1–2](https://people.math.ethz.ch/~hjfurrer/teaching/LongstaffSchwartzAmericanOptionsLeastSquareMonteCarlo.pdf).

## C++ API

- `common/option.h`: option parameters, validation, and put/call payoffs.
- `serial::SimulatePaths`: seeded GBM path generation.
- `serial::TrainExercisePolicy`: fit a reusable policy to supplied paths.
- `serial::EvaluatePolicy`: apply that policy to supplied valuation paths.
- `serial::PriceAmericanOption`: generate training and valuation paths and run
  the complete serial calculation.

These APIs return `std::expected<T, std::string>` for invalid parameters,
malformed path storage, or nonrepresentable numerical results. Path views use
`std::span`; path matrices have contiguous, time-major storage with time zero
included. Training and valuation can have different path counts but must use
the same exercise grid. Supplying paths separately supports deterministic tests
and later comparisons with parallel implementations.

The default run uses 50,000 training paths, 50,000 valuation paths, 50 time steps,
and seed 42. Training uses that seed; valuation uses the seed XOR
`0x9e3779b97f4a7c15`. Both streams use `std::mt19937_64` and
`std::normal_distribution<double>`. Runs are repeatable with the same binary and
standard library. Normal samples are not guaranteed to match across standard
library implementations or future GPU generators; share path data when exact
cross-backend comparisons are required.

Storage is `O(max(training_paths, pricing_paths) * steps)` plus linear regression
workspace. The training matrix is released before the valuation matrix is
allocated. Users must choose path counts that fit available memory.

## Profiling

```sh
bazel build --config=profile //:serial
bazel-bin/implementations/serial/serial --iterations 5 --warmup 1
perf record -g -o profiles/serial.data bazel-bin/implementations/serial/serial
```

`min_ms` and `mean_ms` cover complete `PriceAmericanOption` calls: validation,
allocation, both simulations, policy fitting, valuation, and result statistics.
They exclude CLI parsing, warmup calls, and JSON output. Repeated calls use the
same seed and report the same estimate; the timings measure repeated work rather
than independent statistical experiments. The function boundaries also allow
profilers to distinguish simulation, regression, and policy evaluation.

## Validation

GoogleTest suites cover input validation, payoff definitions, exact quadratic
fits, constant/linear fallbacks, reproducible paths, deterministic zero-volatility
exercise, expiry, zero spot, empty in-the-money sets, standard errors, and CLI
execution. The original paper's eight-path example checks discounting and the
published stopping rule deterministically. Additional tests keep the policy
fixed while changing valuation futures to detect look-ahead decisions.

Seeded statistical checks compare puts and dividend-paying calls against an
independent Cox–Ross–Rubinstein tree, and non-dividend calls against Black–Scholes.
Tolerances account for sampling error and, for the tree comparisons, a small
regression/grid approximation allowance. Standard error excludes uncertainty in
the learned policy and discretization bias.

Run `bazel test --config=release //tests/...` or
`bazel test --config=debug //tests/...`. For memory and undefined-behavior checks,
use `bazel test --config=sanitize //tests/...` on the Linux/GCC host toolchain.
