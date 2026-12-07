#include <array>
#include <cmath>
#include <cstdint>
#include <vector>

#include "common/option.h"
#include "gtest/gtest.h"
#include "implementations/fpga/hls/fit_quadratic_kernel.h"
#include "implementations/fpga/hls/types.h"
#include "implementations/fpga/longstaff_schwartz.h"
#include "implementations/serial/longstaff_schwartz.h"
#include "implementations/serial/regression.h"

namespace lsm::fpga {
namespace {

TEST(FpgaKernelTest, MatchesSerialFitQuadraticAcrossEdgeCases) {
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

        std::vector<Real> x_hw(tc.x.begin(), tc.x.end());
        std::vector<Real> y_hw(tc.y.begin(), tc.y.end());
        QuadraticModelData hw = {};

        FitQuadraticKernel(x_hw.data(), y_hw.data(), &hw,
                           static_cast<std::uint32_t>(x_hw.size()));

        ASSERT_EQ(hw.valid, 1);
        EXPECT_EQ(hw.degree, tc.expected_degree);
        EXPECT_EQ(hw.degree, ref->degree);
        EXPECT_NEAR(hw.center, ref->center, 1e-11);
        EXPECT_NEAR(hw.scale, ref->scale, 1e-11);
        EXPECT_NEAR(hw.c0, ref->coefficients[0], 1e-9);
        EXPECT_NEAR(hw.c1, ref->coefficients[1], 1e-9);
        EXPECT_NEAR(hw.c2, ref->coefficients[2], 1e-9);
    }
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
