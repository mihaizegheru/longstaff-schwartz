#include "implementations/pthreads/longstaff_schwartz.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <random>

namespace lsm::pthreads {
namespace {

// Separate seeds prevent reusing training paths for the reported valuation.
constexpr std::uint64_t kValuationSeedMask = 0x9e3779b97f4a7c15ULL;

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

std::expected<void, std::string> ValidatePaths(const OptionParameters& option,
                                               const PathMatrix& paths) {
    if (auto valid = ValidateOption(option); !valid)
        return valid;

    if (auto valid = ValidateDimensions(paths.path_count, paths.time_steps); !valid) {
        return valid;
    }

    if (paths.values.size() != paths.path_count * (paths.time_steps + 1)) {
        return std::unexpected("path matrix storage does not match its dimensions");
    }

    if (!std::ranges::all_of(paths.values,
                             [](double price) { return std::isfinite(price) && price >= 0.0; })) {
        return std::unexpected("path prices must be finite and nonnegative");
    }

    if (!std::ranges::all_of(paths.PricesAt(0),
                             [&](double price) { return price == option.spot; })) {
        return std::unexpected("all paths must start at the option's spot price");
    }

    return {};
}

bool EarlyExerciseIsPossible(const OptionParameters& option) {
    // With nonpositive dividend yield and nonnegative rates, a call should be
    // held to maturity. Avoid spurious regression-driven exercise in this case.
    return option.maturity > 0.0 && !(option.type == OptionType::kCall &&
                                      option.dividend_yield <= 0.0 && option.interest_rate >= 0.0);
}

// Welford's algorithm includes zero payoffs and avoids subtracting large sums.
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

}  // namespace

std::span<const double> PathMatrix::PricesAt(std::size_t step) const {
    return std::span<const double>(values).subspan(step * path_count, path_count);
}

std::expected<PathMatrix, std::string> SimulatePaths(const OptionParameters& option,
                                                     std::size_t path_count, std::size_t time_steps,
                                                     std::uint64_t seed) {
    if (auto valid = ValidateOption(option); !valid) {
        return std::unexpected(valid.error());
    }

    if (auto valid = ValidateDimensions(path_count, time_steps); !valid) {
        return std::unexpected(valid.error());
    }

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
                                                               std::size_t thread_count) {
    if (thread_count == 0) {
        return std::unexpected("regression thread count must be positive");
    }

    if (auto valid = ValidatePaths(option, paths); !valid) {
        return std::unexpected(valid.error());
    }

    ExercisePolicy policy;
    policy.option_ = option;
    policy.time_steps_ = paths.time_steps;
    policy.continuation_models_.resize(paths.time_steps);

    if (!EarlyExerciseIsPossible(option))
        return policy;

    const double dt = option.maturity / static_cast<double>(paths.time_steps);
    const double discount = std::exp(-option.interest_rate * dt);

    std::vector<double> cash_flows(paths.path_count);
    std::ranges::transform(paths.PricesAt(paths.time_steps), cash_flows.begin(),
                           [&](double price) { return Payoff(option, price); });

    std::vector<double> stock_prices;
    std::vector<double> targets;
    stock_prices.reserve(paths.path_count);
    targets.reserve(paths.path_count);

    for (std::size_t step = paths.time_steps - 1; step > 0; --step) {
        stock_prices.clear();
        targets.clear();
        const auto prices = paths.PricesAt(step);

        for (std::size_t path = 0; path < paths.path_count; ++path) {
            cash_flows[path] *= discount;

            if (!std::isfinite(cash_flows[path])) {
                return std::unexpected("discounted training cash flow overflowed");
            }

            if (Payoff(option, prices[path]) > 0.0) {
                stock_prices.push_back(prices[path]);
                targets.push_back(cash_flows[path]);
            }
        }

        if (stock_prices.empty())
            continue;

        auto model = internal::FitQuadratic(stock_prices, targets, thread_count);

        if (!model)
            return std::unexpected(model.error());

        policy.continuation_models_[step] = *model;

        for (std::size_t path = 0; path < paths.path_count; ++path) {
            const double exercise = Payoff(option, prices[path]);

            if (exercise == 0.0)
                continue;

            const double continuation = model->Predict(prices[path]);

            if (!std::isfinite(continuation)) {
                return std::unexpected("fitted continuation value overflowed");
            }

            if (exercise >= std::max(0.0, continuation))
                cash_flows[path] = exercise;
        }
    }

    RunningMoments continuation;

    for (const double cash_flow : cash_flows)
        continuation.Add(cash_flow * discount);

    if (!std::isfinite(continuation.mean())) {
        return std::unexpected("time-zero continuation value overflowed");
    }

    const double intrinsic = Payoff(option, option.spot);

    // Decide using training paths only, never by maximizing the valuation sample.
    policy.exercise_at_start_ = intrinsic > 0.0 && intrinsic >= continuation.mean();

    return policy;
}

std::expected<PricingResult, std::string> EvaluatePolicy(const ExercisePolicy& policy,
                                                         const PathMatrix& paths) {
    const auto& option = policy.option_;

    if (auto valid = ValidatePaths(option, paths); !valid) {
        return std::unexpected(valid.error());
    }

    if (paths.path_count < 2 || paths.time_steps != policy.time_steps_ ||
        policy.continuation_models_.size() != paths.time_steps) {
        return std::unexpected("valuation needs at least two paths on the policy's grid");
    }

    const double dt = option.maturity / static_cast<double>(paths.time_steps);
    std::vector<double> payoffs(paths.path_count, 0.0);
    std::vector<std::uint8_t> exercised(paths.path_count, 0);
    std::size_t early_exercises = 0;

    if (policy.exercise_at_start_) {
        std::ranges::fill(payoffs, Payoff(option, option.spot));
        std::ranges::fill(exercised, 1);
        early_exercises = paths.path_count;
    } else {
        for (std::size_t step = 1; step < paths.time_steps; ++step) {
            const auto& model = policy.continuation_models_[step];

            if (!model)
                continue;

            const auto prices = paths.PricesAt(step);
            const double discount =
                std::exp(-option.interest_rate * dt * static_cast<double>(step));

            for (std::size_t path = 0; path < paths.path_count; ++path) {
                if (exercised[path])
                    continue;

                const double exercise = Payoff(option, prices[path]);

                if (exercise == 0.0)
                    continue;

                const double continuation = model->Predict(prices[path]);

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
    const double discount = std::exp(-option.interest_rate * option.maturity);

    for (std::size_t path = 0; path < paths.path_count; ++path) {
        const double terminal_payoff = Payoff(option, terminal[path]) * discount;
        european.Add(terminal_payoff);
        american.Add(exercised[path] ? payoffs[path] : terminal_payoff);
    }

    PricingResult result{.price = american.mean(),
                         .standard_error = american.StandardError(),
                         .european_price = european.mean(),
                         .early_exercise_fraction = static_cast<double>(early_exercises) /
                                                    static_cast<double>(paths.path_count)};

    if (!std::isfinite(result.price) || !std::isfinite(result.standard_error) ||
        !std::isfinite(result.european_price)) {
        return std::unexpected("valuation statistics overflowed");
    }

    return result;
}

std::expected<PricingResult, std::string> PriceAmericanOption(const OptionParameters& option,
                                                              const SimulationConfig& config) {
    if (config.thread_count == 0) {
        return std::unexpected("regression thread count must be positive");
    }

    if (auto valid = ValidateOption(option); !valid) {
        return std::unexpected(valid.error());
    }

    if (auto valid = ValidateDimensions(config.training_paths, config.time_steps); !valid) {
        return std::unexpected(valid.error());
    }

    if (auto valid = ValidateDimensions(config.pricing_paths, config.time_steps); !valid) {
        return std::unexpected(valid.error());
    }

    if (config.pricing_paths < 2) {
        return std::unexpected("at least two pricing paths are required");
    }

    if (option.maturity == 0.0) {
        const double intrinsic = Payoff(option, option.spot);
        return PricingResult{.price = intrinsic, .european_price = intrinsic};
    }

    // Release the training matrix before generating the valuation matrix.
    auto policy = [&]() -> std::expected<ExercisePolicy, std::string> {
        auto paths = SimulatePaths(option, config.training_paths, config.time_steps, config.seed);

        if (!paths)
            return std::unexpected(paths.error());

        return TrainExercisePolicy(option, *paths, config.thread_count);
    }();

    if (!policy)
        return std::unexpected(policy.error());

    auto paths = SimulatePaths(option, config.pricing_paths, config.time_steps,
                               config.seed ^ kValuationSeedMask);

    if (!paths)
        return std::unexpected(paths.error());

    return EvaluatePolicy(*policy, *paths);
}

}  // namespace lsm::pthreads
