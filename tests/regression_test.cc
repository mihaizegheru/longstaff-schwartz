#include "implementations/serial/regression.h"

#include <array>
#include <limits>

#include "gtest/gtest.h"

namespace lsm::serial::internal {
namespace {

TEST(RegressionTest, RecoversAnExactQuadraticIncludingExtrapolation) {
    const std::array x = {0.0, 1.0, 2.0, 3.0, 4.0};
    const std::array y = {2.0, 4.0, 12.0, 26.0, 46.0};
    const auto fit = FitQuadratic(x, y);

    ASSERT_TRUE(fit) << fit.error();

    EXPECT_EQ(fit->degree, 2);

    for (const double value : {-1.0, 0.5, 2.5, 5.0}) {
        EXPECT_NEAR(fit->Predict(value), 2.0 - value + 3.0 * value * value, 1e-12);
    }
}

TEST(RegressionTest, HandlesLargeShiftedStockPrices) {
    const std::array x = {1e12, 1e12 + 1.0, 1e12 + 2.0, 1e12 + 3.0};
    const std::array y = {1.0, 4.0, 9.0, 16.0};
    const auto fit = FitQuadratic(x, y);

    ASSERT_TRUE(fit) << fit.error();

    EXPECT_NEAR(fit->Predict(1e12 + 1.5), 6.25, 1e-12);
}

TEST(RegressionTest, UsesMeanWhenAllStockPricesAreIdentical) {
    const std::array x = {36.0, 36.0, 36.0};
    const std::array y = {2.0, 4.0, 9.0};
    const auto fit = FitQuadratic(x, y);

    ASSERT_TRUE(fit) << fit.error();

    EXPECT_EQ(fit->degree, 0);
    EXPECT_NEAR(fit->Predict(36.0), 5.0, 1e-12);
    EXPECT_NEAR(fit->Predict(40.0), 5.0, 1e-12);
}

TEST(RegressionTest, UsesLinearFitForTwoDistinctStockPrices) {
    const std::array x = {1.0, 2.0, 1.0, 2.0};
    const std::array y = {2.0, 4.0, 2.0, 4.0};
    const auto fit = FitQuadratic(x, y);

    ASSERT_TRUE(fit) << fit.error();

    EXPECT_EQ(fit->degree, 1);
    EXPECT_NEAR(fit->Predict(1.5), 3.0, 1e-12);
}

TEST(RegressionTest, SupportsSingleSample) {
    const std::array x = {3.0};
    const std::array y = {7.0};
    const auto fit = FitQuadratic(x, y);

    ASSERT_TRUE(fit) << fit.error();

    EXPECT_EQ(fit->degree, 0);
    EXPECT_DOUBLE_EQ(fit->Predict(3.0), 7.0);
}

TEST(RegressionTest, RejectsEmptyMismatchedAndNonfiniteSamples) {
    const std::array x = {1.0, 2.0};
    const std::array y = {3.0};
    const std::array invalid = {std::numeric_limits<double>::quiet_NaN(), 1.0};

    EXPECT_FALSE(FitQuadratic({}, {}));
    EXPECT_FALSE(FitQuadratic(x, y));
    EXPECT_FALSE(FitQuadratic(invalid, x));
    EXPECT_FALSE(FitQuadratic(x, invalid));
}

}  // namespace
}  // namespace lsm::serial::internal
