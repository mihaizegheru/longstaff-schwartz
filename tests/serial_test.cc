#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <vector>

#include "common/option.h"
#include "gtest/gtest.h"
#include "implementations/serial/longstaff_schwartz.h"

namespace lsm::serial {
namespace {

// Independent Cox-Ross-Rubinstein reference. Its exercise grid is much finer
// than the simulation's grid, so the comparison allows a small policy/grid
// bias.
double BinomialPrice(const OptionParameters& option, std::size_t steps) {
    const double dt = option.maturity / static_cast<double>(steps);
    const double up = std::exp(option.volatility * std::sqrt(dt));
    const double down = 1.0 / up;
    const double probability =
        (std::exp((option.interest_rate - option.dividend_yield) * dt) - down) / (up - down);
    const double discount = std::exp(-option.interest_rate * dt);
    std::vector<double> values(steps + 1);

    for (std::size_t i = 0; i <= steps; ++i) {
        values[i] = Payoff(option, option.spot * std::pow(up, 2.0 * static_cast<double>(i) -
                                                                  static_cast<double>(steps)));
    }

    for (std::size_t step = steps; step > 0; --step) {
        for (std::size_t i = 0; i < step; ++i) {
            const double spot = option.spot * std::pow(up, 2.0 * static_cast<double>(i) -
                                                               static_cast<double>(step - 1));
            values[i] = std::max(Payoff(option, spot), discount * ((1.0 - probability) * values[i] +
                                                                   probability * values[i + 1]));
        }
    }

    return values[0];
}

double BlackScholesCall(const OptionParameters& option) {
    const double sigma_sqrt_t = option.volatility * std::sqrt(option.maturity);
    const double d1 =
        (std::log(option.spot / option.strike) + (option.interest_rate - option.dividend_yield +
                                                  0.5 * option.volatility * option.volatility) *
                                                     option.maturity) /
        sigma_sqrt_t;
    const double d2 = d1 - sigma_sqrt_t;
    const auto cdf = [](double value) { return 0.5 * std::erfc(-value / std::sqrt(2.0)); };
    return option.spot * std::exp(-option.dividend_yield * option.maturity) * cdf(d1) -
           option.strike * std::exp(-option.interest_rate * option.maturity) * cdf(d2);
}

TEST(PathsTest, ProducesPositivePathsWithInitialSpotAndRepeatableSeeds) {
    const OptionParameters option;
    const auto first = SimulatePaths(option, 10, 4, 42);
    const auto repeated = SimulatePaths(option, 10, 4, 42);
    const auto other = SimulatePaths(option, 10, 4, 43);

    ASSERT_TRUE(first) << first.error();

    ASSERT_TRUE(repeated) << repeated.error();

    ASSERT_TRUE(other) << other.error();

    EXPECT_EQ(first->values.size(), 50);
    EXPECT_EQ(first->values, repeated->values);
    EXPECT_NE(first->values, other->values);

    for (double value : first->PricesAt(0))

        EXPECT_DOUBLE_EQ(value, option.spot);

    for (double value : first->values)

        EXPECT_GT(value, 0.0);
}

TEST(PathsTest, ZeroVolatilityFollowsExactRiskNeutralDrift) {
    const OptionParameters option{.dividend_yield = 0.02, .volatility = 0.0};
    const auto paths = SimulatePaths(option, 4, 8, 7);

    ASSERT_TRUE(paths) << paths.error();

    for (std::size_t step = 0; step <= paths->time_steps; ++step) {
        const double time = option.maturity * static_cast<double>(step) / 8.0;
        const double expected =
            option.spot * std::exp((option.interest_rate - option.dividend_yield) * time);

        for (double value : paths->PricesAt(step))

            EXPECT_NEAR(value, expected, 1e-12);
    }
}

TEST(PathsTest, RejectsInvalidDimensionsAndOverflow) {
    EXPECT_FALSE(SimulatePaths({}, 0, 5, 0));
    EXPECT_FALSE(SimulatePaths({}, 2, 0, 0));
    EXPECT_FALSE(SimulatePaths({}, std::numeric_limits<std::size_t>::max(), 2, 0));
    EXPECT_FALSE(SimulatePaths({}, 2, std::numeric_limits<std::size_t>::max(), 0));
    EXPECT_FALSE(SimulatePaths({.dividend_yield = -1000.0, .volatility = 0.0}, 2, 1, 0));
}

TEST(SerialTest, ReproducesThePapersEightPathWorkedExample) {
    // Longstaff & Schwartz (2001), section 1. Reusing the paths is deliberate:
    // this is a deterministic check of the published stopping rule, not an
    // out-of-sample estimate. Production PriceAmericanOption uses fresh paths.
    const OptionParameters option{.spot = 1.0, .strike = 1.1, .maturity = 3.0};
    const PathMatrix paths{
        .path_count = 8,
        .time_steps = 3,
        .values = {1.00, 1.00, 1.00, 1.00, 1.00, 1.00, 1.00, 1.00, 1.09, 1.16, 1.22,
                   0.93, 1.11, 0.76, 0.92, 0.88, 1.08, 1.26, 1.07, 0.97, 1.56, 0.77,
                   0.84, 1.22, 1.34, 1.54, 1.03, 0.92, 1.52, 0.90, 1.01, 1.34}};
    const auto policy = TrainExercisePolicy(option, paths);

    ASSERT_TRUE(policy) << policy.error();

    const auto result = EvaluatePolicy(*policy, paths);

    ASSERT_TRUE(result) << result.error();

    const double expected =
        (0.07 * std::exp(-0.18) + (0.17 + 0.34 + 0.18 + 0.22) * std::exp(-0.06)) / 8.0;

    EXPECT_NEAR(result->price, expected, 1e-12);
    EXPECT_NEAR(result->price, 0.1144, 0.00005);
    EXPECT_DOUBLE_EQ(result->early_exercise_fraction, 0.5);
    EXPECT_NEAR(result->european_price, 0.0564, 0.00005);
}

TEST(SerialTest, MaturityOnlyPathsHaveKnownMeanAndStandardError) {
    const OptionParameters option{.spot = 10.0, .strike = 10.0, .interest_rate = 0.1};
    const PathMatrix paths{
        .path_count = 4, .time_steps = 1, .values = {10.0, 10.0, 10.0, 10.0, 8.0, 10.0, 6.0, 12.0}};
    const auto policy = TrainExercisePolicy(option, paths);

    ASSERT_TRUE(policy) << policy.error();

    const auto result = EvaluatePolicy(*policy, paths);

    ASSERT_TRUE(result) << result.error();

    EXPECT_NEAR(result->price, 1.5 * std::exp(-0.1), 1e-12);
    EXPECT_NEAR(result->standard_error, std::sqrt(11.0 / 12.0) * std::exp(-0.1), 1e-12);
    EXPECT_DOUBLE_EQ(result->price, result->european_price);
    EXPECT_DOUBLE_EQ(result->early_exercise_fraction, 0.0);
}

TEST(SerialTest, FixedPolicyDoesNotLookAheadOnValuationPaths) {
    const OptionParameters option{.spot = 10.0, .strike = 10.0, .interest_rate = 0.0};
    // Identical state at time 1 means both paths must make the same decision,
    // despite radically different future payoffs on the valuation sample.
    const PathMatrix training{
        .path_count = 2, .time_steps = 2, .values = {10.0, 10.0, 8.0, 8.0, 10.0, 10.0}};
    const PathMatrix valuation{
        .path_count = 2, .time_steps = 2, .values = {10.0, 10.0, 8.0, 8.0, 0.0, 10.0}};
    const auto policy = TrainExercisePolicy(option, training);

    ASSERT_TRUE(policy) << policy.error();

    const auto result = EvaluatePolicy(*policy, valuation);

    ASSERT_TRUE(result) << result.error();

    EXPECT_DOUBLE_EQ(result->price, 2.0);
    EXPECT_DOUBLE_EQ(result->standard_error, 0.0);
    EXPECT_DOUBLE_EQ(result->early_exercise_fraction, 1.0);
    EXPECT_DOUBLE_EQ(result->european_price, 5.0);
}

TEST(SerialTest, TimeZeroDecisionUsesOnlyTheTrainingSample) {
    const OptionParameters option{.spot = 8.0, .strike = 10.0, .interest_rate = 0.0};
    const PathMatrix training{.path_count = 2, .time_steps = 1, .values = {8.0, 8.0, 5.0, 5.0}};
    const PathMatrix valuation{.path_count = 2, .time_steps = 1, .values = {8.0, 8.0, 10.0, 10.0}};
    const auto policy = TrainExercisePolicy(option, training);

    ASSERT_TRUE(policy) << policy.error();

    const auto result = EvaluatePolicy(*policy, valuation);

    ASSERT_TRUE(result) << result.error();

    EXPECT_DOUBLE_EQ(result->price, 0.0);  // No max(intrinsic, valuation mean).
    EXPECT_DOUBLE_EQ(result->early_exercise_fraction, 0.0);
}

TEST(SerialTest, DeterministicPutExercisesImmediately) {
    const auto result =
        PriceAmericanOption({.spot = 20.0, .strike = 40.0, .volatility = 0.0},
                            {.training_paths = 4, .pricing_paths = 4, .time_steps = 10});

    ASSERT_TRUE(result) << result.error();

    EXPECT_DOUBLE_EQ(result->price, 20.0);
    EXPECT_DOUBLE_EQ(result->standard_error, 0.0);
    EXPECT_DOUBLE_EQ(result->early_exercise_fraction, 1.0);
}

TEST(SerialTest, ZeroVolatilityMatchesBestGridExerciseForPutAndCall) {
    for (const auto type : {OptionType::kPut, OptionType::kCall}) {
        const OptionParameters option{.type = type,
                                      .spot = 50.0,
                                      .strike = 45.0,
                                      .interest_rate = -0.02,
                                      .dividend_yield = 0.08,
                                      .volatility = 0.0,
                                      .maturity = 2.0};
        constexpr std::size_t kSteps = 20;
        double expected = 0.0;

        for (std::size_t step = 0; step <= kSteps; ++step) {
            const double time = option.maturity * static_cast<double>(step) / kSteps;
            expected = std::max(
                expected,
                Payoff(
                    option,
                    option.spot * std::exp((option.interest_rate - option.dividend_yield) * time)) *
                    std::exp(-option.interest_rate * time));
        }

        const auto result = PriceAmericanOption(
            option, {.training_paths = 4, .pricing_paths = 4, .time_steps = kSteps});

        ASSERT_TRUE(result) << result.error();

        EXPECT_NEAR(result->price, expected, 1e-12);
        EXPECT_NEAR(result->standard_error, 0.0, 1e-12);
    }
}

TEST(SerialTest, ExpiredOptionsReturnIntrinsicValue) {
    for (const auto type : {OptionType::kPut, OptionType::kCall}) {
        const OptionParameters option{.type = type, .spot = 45.0, .maturity = 0.0};
        const auto result = PriceAmericanOption(option);

        ASSERT_TRUE(result) << result.error();

        EXPECT_DOUBLE_EQ(result->price, Payoff(option, option.spot));
        EXPECT_DOUBLE_EQ(result->standard_error, 0.0);
    }
}

TEST(SerialTest, ZeroSpotAndNoInTheMoneyPathsAreHandled) {
    const auto put = PriceAmericanOption(
        {.spot = 0.0}, {.training_paths = 2, .pricing_paths = 2, .time_steps = 3});

    ASSERT_TRUE(put) << put.error();

    EXPECT_DOUBLE_EQ(put->price, 40.0);
    const auto worthless =
        PriceAmericanOption({.spot = 100.0, .volatility = 0.0},
                            {.training_paths = 2, .pricing_paths = 2, .time_steps = 3});

    ASSERT_TRUE(worthless) << worthless.error();

    EXPECT_DOUBLE_EQ(worthless->price, 0.0);
    EXPECT_DOUBLE_EQ(worthless->standard_error, 0.0);
}

TEST(SerialTest, SeedReproducesTheEntireEstimate) {
    SimulationConfig config{.training_paths = 1000, .pricing_paths = 1000, .time_steps = 10};
    const auto first = PriceAmericanOption({}, config);
    const auto repeated = PriceAmericanOption({}, config);

    ASSERT_TRUE(first) << first.error();

    ASSERT_TRUE(repeated) << repeated.error();

    EXPECT_DOUBLE_EQ(first->price, repeated->price);
    EXPECT_DOUBLE_EQ(first->standard_error, repeated->standard_error);
    ++config.seed;
    const auto changed = PriceAmericanOption({}, config);

    ASSERT_TRUE(changed) << changed.error();

    EXPECT_NE(first->price, changed->price);
}

TEST(SerialTest, RejectsInvalidSimulationAndMalformedPaths) {
    EXPECT_FALSE(PriceAmericanOption({}, {.training_paths = 0}));
    EXPECT_FALSE(PriceAmericanOption({}, {.pricing_paths = 1}));
    EXPECT_FALSE(PriceAmericanOption({}, {.time_steps = 0}));
    EXPECT_FALSE(PriceAmericanOption({.volatility = -1.0}));
    EXPECT_FALSE(TrainExercisePolicy({}, {}));
    EXPECT_FALSE(
        TrainExercisePolicy({}, {.path_count = 2, .time_steps = 1, .values = {36.0, 36.0, 35.0}}));

    for (const double invalid : {-1.0, std::numeric_limits<double>::quiet_NaN(),
                                 std::numeric_limits<double>::infinity()}) {
        EXPECT_FALSE(TrainExercisePolicy(
            {}, {.path_count = 2, .time_steps = 1, .values = {36.0, 36.0, 35.0, invalid}}));
    }

    EXPECT_FALSE(TrainExercisePolicy(
        {}, {.path_count = 2, .time_steps = 1, .values = {35.0, 36.0, 35.0, 35.0}}));
    const auto paths = SimulatePaths({}, 2, 1, 0);

    ASSERT_TRUE(paths) << paths.error();

    const auto policy = TrainExercisePolicy({}, *paths);

    ASSERT_TRUE(policy) << policy.error();

    const auto wrong_grid = SimulatePaths({}, 2, 2, 0);
    const auto too_small = SimulatePaths({}, 1, 1, 0);

    ASSERT_TRUE(wrong_grid);

    ASSERT_TRUE(too_small);

    EXPECT_FALSE(EvaluatePolicy(*policy, *wrong_grid));
    EXPECT_FALSE(EvaluatePolicy(*policy, *too_small));
}

TEST(SerialTest, AmericanPutsAgreeWithBinomialReference) {
    for (const double spot : {36.0, 40.0, 44.0}) {
        const OptionParameters option{.spot = spot};
        const auto result = PriceAmericanOption(
            option, {.training_paths = 40000, .pricing_paths = 60000, .time_steps = 50});

        ASSERT_TRUE(result) << result.error();

        const double reference = BinomialPrice(option, 1200);

        EXPECT_NEAR(result->price, reference, 5.0 * result->standard_error + 0.06);
        EXPECT_GT(result->price, result->european_price);
        EXPECT_GT(result->early_exercise_fraction, 0.0);
    }
}

TEST(SerialTest, NonDividendCallMatchesEuropeanBlackScholesValue) {
    const OptionParameters option{.type = OptionType::kCall, .spot = 40.0};
    const auto result = PriceAmericanOption(
        option, {.training_paths = 1000, .pricing_paths = 100000, .time_steps = 20});

    ASSERT_TRUE(result) << result.error();

    EXPECT_DOUBLE_EQ(result->price, result->european_price);
    EXPECT_DOUBLE_EQ(result->early_exercise_fraction, 0.0);
    EXPECT_NEAR(result->price, BlackScholesCall(option), 5.0 * result->standard_error);
}

TEST(SerialTest, DividendPayingCallAgreesWithBinomialReference) {
    const OptionParameters option{
        .type = OptionType::kCall, .spot = 40.0, .interest_rate = 0.03, .dividend_yield = 0.1};
    const auto result = PriceAmericanOption(
        option, {.training_paths = 50000, .pricing_paths = 60000, .time_steps = 50});

    ASSERT_TRUE(result) << result.error();

    EXPECT_NEAR(result->price, BinomialPrice(option, 1200), 5.0 * result->standard_error + 0.06);
    EXPECT_GT(result->early_exercise_fraction, 0.0);
}

}  // namespace
}  // namespace lsm::serial
