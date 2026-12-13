#include "implementations/fpga/longstaff_schwartz.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>
#include <random>
#include <span>
#include <string>
#include <vector>

#include "common/option.h"
#include "implementations/fpga/hls/types.h"
#include "implementations/fpga/xrt_regression.h"

namespace lsm::fpga {
namespace {

constexpr std::uint64_t kValuationSeedMask = 0x9e3779b97f4a7c15ULL;

using Clock = std::chrono::steady_clock;

double ElapsedMs(Clock::time_point start, Clock::time_point end) {
    return std::chrono::duration<double, std::milli>(end - start).count();
}

struct PathMatrix {
    std::size_t path_count = 0;
    std::size_t time_steps = 0;
    std::vector<double> values;

    std::span<const double> PricesAt(std::size_t step) const {
        return std::span<const double>(values).subspan(step * path_count, path_count);
    }
};

struct ExercisePolicy {
    OptionParameters option;
    std::size_t time_steps = 0;
    bool exercise_at_start = false;
    std::vector<std::optional<QuadraticModelData>> continuation_models;
};

bool EarlyExerciseIsPossible(const OptionParameters& option) {
    return option.maturity > 0.0 && !(option.type == OptionType::kCall &&
                                      option.dividend_yield <= 0.0 && option.interest_rate >= 0.0);
}

double Predict(const QuadraticModelData& model, double stock_price) {
    const double z = (stock_price - model.center) / model.scale;
    return std::fma(std::fma(model.c2, z, model.c1), z, model.c0);
}

class RunningMoments {
public:
    void Add(double value) {
        ++count_;
        const double delta = value - mean_;
        mean_ += delta / static_cast<double>(count_);
        sum_squared_deviations_ += delta * (value - mean_);
    }

    double mean() const {
        return mean_;
    }

    double StandardError() const {
        return std::sqrt(std::max(0.0, sum_squared_deviations_) / static_cast<double>(count_ - 1) /
                         static_cast<double>(count_));
    }

private:
    std::size_t count_ = 0;
    double mean_ = 0.0;
    double sum_squared_deviations_ = 0.0;
};

std::expected<void, std::string> ValidateDimensions(std::size_t path_count,
                                                    std::size_t time_steps) {
    if (path_count == 0 || time_steps == 0) {
        return std::unexpected("path count and time steps must be positive");
    }

    if (time_steps == std::numeric_limits<std::size_t>::max() ||
        path_count > std::vector<double>().max_size() / (time_steps + 1)) {
        return std::unexpected("path matrix dimensions exceed vector capacity");
    }

    return {};
}

std::expected<PathMatrix, std::string> SimulatePaths(const OptionParameters& option,
                                                     std::size_t path_count, std::size_t time_steps,
                                                     std::uint64_t seed) {
    PathMatrix paths{.path_count = path_count,
                     .time_steps = time_steps,
                     .values = std::vector<double>(path_count * (time_steps + 1))};
    std::fill_n(paths.values.begin(), path_count, option.spot);

    const double dt = option.maturity / static_cast<double>(time_steps);
    const double drift = (option.interest_rate - option.dividend_yield -
                          0.5 * option.volatility * option.volatility) *
                         dt;
    const double diffusion = option.volatility * std::sqrt(dt);

    if (!std::isfinite(drift) || !std::isfinite(diffusion)) {
        return std::unexpected("GBM transition parameters overflowed");
    }

    std::mt19937_64 generator(seed);
    std::normal_distribution<double> normal;

    for (std::size_t step = 1; step <= time_steps; ++step) {
        for (std::size_t path = 0; path < path_count; ++path) {
            const double shock = diffusion == 0.0 ? 0.0 : diffusion * normal(generator);
            const double previous = paths.values[(step - 1) * path_count + path];
            const double price = previous == 0.0 ? 0.0 : previous * std::exp(drift + shock);

            if (!std::isfinite(price)) {
                return std::unexpected("simulated stock price overflowed");
            }

            paths.values[step * path_count + path] = price;
        }
    }

    return paths;
}

std::expected<ExercisePolicy, std::string> TrainExercisePolicy(const OptionParameters& option,
                                                               const PathMatrix& paths,
                                                               FpgaQuadraticFitter& fitter) {
    ExercisePolicy policy;
    policy.option = option;
    policy.time_steps = paths.time_steps;
    policy.continuation_models.resize(paths.time_steps);

    if (!EarlyExerciseIsPossible(option)) {
        return policy;
    }

    const double dt = option.maturity / static_cast<double>(paths.time_steps);
    const double discount = std::exp(-option.interest_rate * dt);

    std::vector<double> cash_flows(paths.path_count);
    std::ranges::transform(paths.PricesAt(paths.time_steps), cash_flows.begin(),
                           [&](double price) { return Payoff(option, price); });

    // In-the-money samples go straight into the kernel input buffers (CMA in
    // --mmio), so there is no separate host-to-device copy per time step.
    const auto stock_prices = fitter.stock_prices_buffer();
    const auto targets = fitter.targets_buffer();

    for (std::size_t step = paths.time_steps - 1; step > 0; --step) {
        std::size_t sample_count = 0;
        const auto prices = paths.PricesAt(step);

        for (std::size_t path = 0; path < paths.path_count; ++path) {
            cash_flows[path] *= discount;

            if (!std::isfinite(cash_flows[path])) {
                return std::unexpected("discounted training cash flow overflowed");
            }

            if (Payoff(option, prices[path]) > 0.0) {
                stock_prices[sample_count] = static_cast<Real>(prices[path]);
                targets[sample_count] = static_cast<Real>(cash_flows[path]);
                ++sample_count;
            }
        }

        if (sample_count == 0) {
            continue;
        }

        // FPGA offload: replaces implementations/serial/regression.cc::FitQuadratic.
        auto model = fitter.FitBuffered(sample_count);

        if (!model) {
            return std::unexpected(model.error());
        }

        policy.continuation_models[step] = *model;

        for (std::size_t path = 0; path < paths.path_count; ++path) {
            const double exercise = Payoff(option, prices[path]);

            if (exercise == 0.0) {
                continue;
            }

            const double continuation = Predict(*model, prices[path]);

            if (!std::isfinite(continuation)) {
                return std::unexpected("fitted continuation value overflowed");
            }

            if (exercise >= std::max(0.0, continuation)) {
                cash_flows[path] = exercise;
            }
        }
    }

    RunningMoments continuation;

    for (const double cash_flow : cash_flows) {
        continuation.Add(cash_flow * discount);
    }

    if (!std::isfinite(continuation.mean())) {
        return std::unexpected("time-zero continuation value overflowed");
    }

    const double intrinsic = Payoff(option, option.spot);
    policy.exercise_at_start = intrinsic > 0.0 && intrinsic >= continuation.mean();
    return policy;
}

std::expected<PricingResult, std::string> EvaluatePolicy(const ExercisePolicy& policy,
                                                         const PathMatrix& paths) {
    const auto& option = policy.option;
    const double dt = option.maturity / static_cast<double>(paths.time_steps);
    std::vector<double> payoffs(paths.path_count, 0.0);
    std::vector<std::uint8_t> exercised(paths.path_count, 0);
    std::size_t early_exercises = 0;

    if (policy.exercise_at_start) {
        std::ranges::fill(payoffs, Payoff(option, option.spot));
        std::ranges::fill(exercised, 1);
        early_exercises = paths.path_count;
    } else {
        for (std::size_t step = 1; step < paths.time_steps; ++step) {
            const auto& model = policy.continuation_models[step];

            if (!model) {
                continue;
            }

            const auto prices = paths.PricesAt(step);
            const double discount =
                std::exp(-option.interest_rate * dt * static_cast<double>(step));

            for (std::size_t path = 0; path < paths.path_count; ++path) {
                if (exercised[path] != 0) {
                    continue;
                }

                const double exercise = Payoff(option, prices[path]);

                if (exercise == 0.0) {
                    continue;
                }

                const double continuation = Predict(*model, prices[path]);

                if (!std::isfinite(continuation)) {
                    return std::unexpected("valuation continuation value overflowed");
                }

                if (exercise >= std::max(0.0, continuation)) {
                    payoffs[path] = exercise * discount;
                    exercised[path] = 1;
                    ++early_exercises;
                }
            }
        }
    }

    RunningMoments american;
    RunningMoments european;

    const auto terminal = paths.PricesAt(paths.time_steps);
    const double terminal_discount = std::exp(-option.interest_rate * option.maturity);

    for (std::size_t path = 0; path < paths.path_count; ++path) {
        const double terminal_payoff = Payoff(option, terminal[path]) * terminal_discount;
        european.Add(terminal_payoff);
        american.Add(exercised[path] != 0 ? payoffs[path] : terminal_payoff);
    }

    PricingResult result;
    result.price = american.mean();
    result.standard_error = american.StandardError();
    result.european_price = european.mean();
    result.early_exercise_fraction =
        static_cast<double>(early_exercises) / static_cast<double>(paths.path_count);

    if (!std::isfinite(result.price) || !std::isfinite(result.standard_error) ||
        !std::isfinite(result.european_price)) {
        return std::unexpected("valuation statistics overflowed");
    }

    return result;
}

}  // namespace

std::expected<PricingResult, std::string> PriceAmericanOption(const OptionParameters& option,
                                                              const SimulationConfig& sim_config,
                                                              const HostConfig& host_config) {
    if (auto valid = ValidateOption(option); !valid) {
        return std::unexpected(valid.error());
    }

    if (auto valid = ValidateDimensions(sim_config.training_paths, sim_config.time_steps); !valid) {
        return std::unexpected(valid.error());
    }

    if (auto valid = ValidateDimensions(sim_config.pricing_paths, sim_config.time_steps); !valid) {
        return std::unexpected(valid.error());
    }

    if (sim_config.pricing_paths < 2) {
        return std::unexpected("at least two pricing paths are required");
    }

    if (option.maturity == 0.0) {
        const double intrinsic = Payoff(option, option.spot);
        return PricingResult{.price = intrinsic, .european_price = intrinsic};
    }

    const auto total_start = Clock::now();
    StageTimingsMs timings;

    auto policy = [&]() -> std::expected<ExercisePolicy, std::string> {
        const auto t_sim0 = Clock::now();
        auto paths = SimulatePaths(option, sim_config.training_paths, sim_config.time_steps,
                                   sim_config.seed);
        const auto t_sim1 = Clock::now();
        timings.simulate_train_ms = ElapsedMs(t_sim0, t_sim1);

        if (!paths) {
            return std::unexpected(paths.error());
        }

        auto fitter = FpgaQuadraticFitter::Create(host_config, sim_config.training_paths);

        if (!fitter) {
            return std::unexpected(fitter.error());
        }

        auto trained = TrainExercisePolicy(option, *paths, *fitter);
        const auto t_train1 = Clock::now();
        timings.train_ms = ElapsedMs(t_sim1, t_train1);
        timings.sync_to_device_ms = fitter->timings().sync_to_device_ms;
        timings.kernel_ms = fitter->timings().kernel_ms;
        timings.sync_from_device_ms = fitter->timings().sync_from_device_ms;
        return trained;
    }();

    if (!policy) {
        return std::unexpected(policy.error());
    }

    const auto t_val_sim0 = Clock::now();
    auto val_paths = SimulatePaths(option, sim_config.pricing_paths, sim_config.time_steps,
                                   sim_config.seed ^ kValuationSeedMask);
    const auto t_val_sim1 = Clock::now();
    timings.simulate_val_ms = ElapsedMs(t_val_sim0, t_val_sim1);

    if (!val_paths) {
        return std::unexpected(val_paths.error());
    }

    auto result = EvaluatePolicy(*policy, *val_paths);
    const auto total_end = Clock::now();

    if (!result) {
        return std::unexpected(result.error());
    }

    timings.evaluate_ms = ElapsedMs(t_val_sim1, total_end);
    timings.total_ms = ElapsedMs(total_start, total_end);
    result->timings = timings;
    return result;
}

}  // namespace lsm::fpga
