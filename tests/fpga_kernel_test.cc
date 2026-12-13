#include <algorithm>
#include <cmath>
#include <cstdint>
#include <random>
#include <vector>

#include "common/option.h"
#include "gtest/gtest.h"
#include "implementations/fpga/hls/train_step_kernel.h"
#include "implementations/fpga/hls/types.h"
#include "implementations/fpga/longstaff_schwartz.h"
#include "implementations/serial/longstaff_schwartz.h"
#include "implementations/serial/regression.h"

namespace lsm::fpga {
namespace {

QuadraticModelData RunStep(const std::vector<double>& prices, const std::vector<double>& cash_in,
                           double discount, double strike, bool is_put,
                           std::vector<Real>& cash_out) {
    std::vector<Real> p(prices.begin(), prices.end());
    std::vector<Real> c(cash_in.begin(), cash_in.end());
    cash_out.assign(prices.size(), static_cast<Real>(-1.0));
    QuadraticModelData model = {};
    TrainStepKernel(p.data(), c.data(), cash_out.data(), &model, discount, strike, is_put ? 1u : 0u,
                    static_cast<std::uint32_t>(prices.size()));
    return model;
}

TEST(FpgaKernelTest, FitMatchesSerialFitQuadraticAcrossEdgeCases) {
    struct Case {
        std::vector<double> x;
        std::vector<double> y;
        int expected_degree;
    };

    const std::vector<Case> cases = {
        {{0.0, 1.0, 2.0, 3.0, 4.0}, {2.0, 4.0, 12.0, 26.0, 46.0}, 2},
        {{1e12, 1e12 + 1.0, 1e12 + 2.0, 1e12 + 3.0}, {1.0, 4.0, 9.0, 16.0}, 2},
        {{36.0, 36.0, 36.0}, {2.0, 4.0, 9.0}, 0},
        {{1.0, 2.0, 1.0, 2.0}, {2.0, 4.0, 2.0, 4.0}, 1},
        {{3.0}, {7.0}, 0},
    };

    for (const auto& tc : cases) {
        const auto ref = serial::internal::FitQuadratic(tc.x, tc.y);

        ASSERT_TRUE(ref) << ref.error();

        // A put with a huge strike puts every path in the money; discount 1
        // makes the targets the cash flows themselves.
        std::vector<Real> cash_out;
        const auto hw = RunStep(tc.x, tc.y, 1.0, 1e15, true, cash_out);

        ASSERT_EQ(hw.valid, 1);
        EXPECT_EQ(hw.sample_count, tc.x.size());
        EXPECT_EQ(hw.degree, tc.expected_degree);
        EXPECT_EQ(hw.degree, ref->degree);
        EXPECT_NEAR(hw.center, ref->center, 1e-11);
        EXPECT_NEAR(hw.scale, ref->scale, 1e-11);
        EXPECT_NEAR(hw.c0, ref->coefficients[0], 1e-9);
        EXPECT_NEAR(hw.c1, ref->coefficients[1], 1e-9);
        EXPECT_NEAR(hw.c2, ref->coefficients[2], 1e-9);
    }
}

TEST(FpgaKernelTest, StepMatchesSerialBackwardInductionStep) {
    std::mt19937_64 rng(7);
    std::lognormal_distribution<double> spot_dist(std::log(36.0), 0.25);
    std::uniform_real_distribution<double> cash_dist(0.0, 20.0);
    const std::size_t count = 5003;
    std::vector<double> prices(count);
    std::vector<double> cash(count);

    for (std::size_t i = 0; i < count; ++i) {
        prices[i] = spot_dist(rng);
        cash[i] = i % 3 == 0 ? 0.0 : cash_dist(rng);
    }

    const OptionParameters option{.type = OptionType::kPut, .strike = 40.0};
    const double discount = std::exp(-0.06 * 0.04);

    std::vector<double> expected(count);
    std::vector<double> itm_x;
    std::vector<double> itm_y;

    for (std::size_t i = 0; i < count; ++i) {
        expected[i] = cash[i] * discount;

        if (Payoff(option, prices[i]) > 0.0) {
            itm_x.push_back(prices[i]);
            itm_y.push_back(expected[i]);
        }
    }

    const auto ref = serial::internal::FitQuadratic(itm_x, itm_y);

    ASSERT_TRUE(ref) << ref.error();

    for (std::size_t i = 0; i < count; ++i) {
        const double exercise = Payoff(option, prices[i]);

        if (exercise > 0.0 && exercise >= std::max(0.0, ref->Predict(prices[i]))) {
            expected[i] = exercise;
        }
    }

    std::vector<Real> cash_out;
    const auto hw = RunStep(prices, cash, discount, option.strike, true, cash_out);

    ASSERT_EQ(hw.valid, 1);
    EXPECT_EQ(hw.status, 0u);
    EXPECT_EQ(hw.sample_count, itm_x.size());
    EXPECT_EQ(hw.degree, ref->degree);

    for (std::size_t i = 0; i < count; ++i) {
        ASSERT_EQ(static_cast<double>(cash_out[i]), expected[i]) << "path " << i;
    }
}

TEST(FpgaKernelTest, StepWithoutInTheMoneyPathsOnlyDiscounts) {
    std::vector<Real> cash_out;
    const auto hw = RunStep({50.0, 60.0}, {1.0, 2.0}, 0.5, 40.0, true, cash_out);

    EXPECT_EQ(hw.valid, 0);
    EXPECT_EQ(hw.sample_count, 0u);
    EXPECT_EQ(cash_out[0], 0.5);
    EXPECT_EQ(cash_out[1], 1.0);
}

TEST(FpgaKernelTest, EndToEndPricingMatchesSerialOnPutAndDividendCall) {
    const std::vector<OptionParameters> options = {
        OptionParameters{.type = OptionType::kPut,
                         .spot = 28.0,
                         .strike = 40.0,
                         .interest_rate = 0.06,
                         .dividend_yield = 0.0,
                         .volatility = 0.3,
                         .maturity = 2.0},
        OptionParameters{.type = OptionType::kCall,
                         .spot = 40.0,
                         .strike = 40.0,
                         .interest_rate = 0.03,
                         .dividend_yield = 0.10,
                         .volatility = 0.25,
                         .maturity = 1.0},
    };

    for (const auto& option : options) {
        const auto serial_res = serial::PriceAmericanOption(
            option, {.training_paths = 4096, .pricing_paths = 4096, .time_steps = 25, .seed = 42});

        ASSERT_TRUE(serial_res) << serial_res.error();

        const auto fpga_res = PriceAmericanOption(
            option, {.training_paths = 4096, .pricing_paths = 4096, .time_steps = 25, .seed = 42},
            {.emulate_on_cpu = true});

        ASSERT_TRUE(fpga_res) << fpga_res.error();

        EXPECT_NEAR(fpga_res->price, serial_res->price, 1e-9);
        EXPECT_NEAR(fpga_res->european_price, serial_res->european_price, 1e-12);
        EXPECT_NEAR(fpga_res->early_exercise_fraction, serial_res->early_exercise_fraction, 1e-9);
    }
}

}  // namespace
}  // namespace lsm::fpga
