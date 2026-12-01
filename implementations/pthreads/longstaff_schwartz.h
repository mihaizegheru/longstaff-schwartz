#ifndef LONGSTAFF_SCHWARTZ_IMPLEMENTATIONS_PTHREADS_LONGSTAFF_SCHWARTZ_H_
#define LONGSTAFF_SCHWARTZ_IMPLEMENTATIONS_PTHREADS_LONGSTAFF_SCHWARTZ_H_

#include <cstddef>
#include <cstdint>
#include <expected>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "common/option.h"
#include "implementations/pthreads/regression.h"

namespace lsm::pthreads {

struct SimulationConfig {
    std::size_t training_paths = 50000;
    std::size_t pricing_paths = 50000;
    std::size_t time_steps = 50;
    std::uint64_t seed = 42;

    // Total threads used by each regression, including its caller.
    std::size_t thread_count = 4;
};

// Time-major layout: values[step * path_count + path]. Includes time zero.
// Public pricing entry points validate dimensions, prices, and initial spots.
struct PathMatrix {
    std::size_t path_count = 0;
    std::size_t time_steps = 0;
    std::vector<double> values;

    // Requires valid dimensions and step <= time_steps.
    [[nodiscard]] std::span<const double> PricesAt(std::size_t step) const;
};

struct PricingResult {
    double price = 0.0;

    // Sampling error conditional on the learned policy; excludes training error.
    double standard_error = 0.0;

    // Maturity-only payoff averaged over the same valuation paths.
    double european_price = 0.0;

    double early_exercise_fraction = 0.0;
};

// Construct policies with TrainExercisePolicy; reuse them on independent paths.
class ExercisePolicy {
public:
    [[nodiscard]] const OptionParameters& option() const {
        return option_;
    }

    [[nodiscard]] std::size_t time_steps() const {
        return time_steps_;
    }

private:
    friend std::expected<ExercisePolicy, std::string> TrainExercisePolicy(
        const OptionParameters& option, const PathMatrix& paths, std::size_t thread_count);

    friend std::expected<PricingResult, std::string> EvaluatePolicy(const ExercisePolicy& policy,
                                                                    const PathMatrix& paths);

    OptionParameters option_;
    std::size_t time_steps_ = 0;
    bool exercise_at_start_ = false;
    std::vector<std::optional<internal::QuadraticModel>> continuation_models_;
};

// Exact risk-neutral GBM transitions; the seed reproduces paths on the same
// standard-library implementation. No Euler discretization or shared RNG state.
[[nodiscard]] std::expected<PathMatrix, std::string> SimulatePaths(const OptionParameters& option,
                                                                   std::size_t path_count,
                                                                   std::size_t time_steps,
                                                                   std::uint64_t seed);

// Fits constant/linear/quadratic continuation values on in-the-money paths,
// discounting realized future cash flows rather than fitted continuation
// values. Only the regression sample loops run in parallel.
[[nodiscard]] std::expected<ExercisePolicy, std::string> TrainExercisePolicy(
    const OptionParameters& option, const PathMatrix& paths, std::size_t thread_count = 4);

// Applies the fixed policy forward, exercising at most once per path. Requires
// at least two paths to estimate a standard error and the policy's time grid.
[[nodiscard]] std::expected<PricingResult, std::string> EvaluatePolicy(const ExercisePolicy& policy,
                                                                       const PathMatrix& paths);

// Fits and evaluates on distinct pseudorandom streams. Exercise is allowed at
// time zero and at each equally spaced grid point (a Bermudan approximation).
[[nodiscard]] std::expected<PricingResult, std::string> PriceAmericanOption(
    const OptionParameters& option, const SimulationConfig& config = {});

}  // namespace lsm::pthreads

#endif  // LONGSTAFF_SCHWARTZ_IMPLEMENTATIONS_PTHREADS_LONGSTAFF_SCHWARTZ_H_
