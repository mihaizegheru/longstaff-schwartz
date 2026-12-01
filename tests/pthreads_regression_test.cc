#include <array>
#include <cmath>
#include <future>
#include <limits>
#include <vector>

#include "gtest/gtest.h"
#include "implementations/pthreads/regression.h"
#include "implementations/serial/regression.h"

namespace lsm::pthreads::internal {
namespace {

class PthreadsRegressionTest : public testing::TestWithParam<std::size_t> {};

TEST_P(PthreadsRegressionTest, RecoversAnExactQuadraticIncludingExtrapolation) {
    const std::array x = {0.0, 1.0, 2.0, 3.0, 4.0};
    const std::array y = {2.0, 4.0, 12.0, 26.0, 46.0};
    const auto fit = FitQuadratic(x, y, GetParam());

    ASSERT_TRUE(fit) << fit.error();
    EXPECT_EQ(fit->degree, 2);

    for (const double value : {-1.0, 0.5, 2.5, 5.0}) {
        EXPECT_NEAR(fit->Predict(value), 2.0 - value + 3.0 * value * value, 1e-12);
    }
}

TEST_P(PthreadsRegressionTest, HandlesLargeShiftedStockPrices) {
    const std::array x = {1e12, 1e12 + 1.0, 1e12 + 2.0, 1e12 + 3.0};
    const std::array y = {1.0, 4.0, 9.0, 16.0};
    const auto fit = FitQuadratic(x, y, GetParam());

    ASSERT_TRUE(fit) << fit.error();
    EXPECT_NEAR(fit->Predict(1e12 + 1.5), 6.25, 1e-12);
}

TEST_P(PthreadsRegressionTest, HandlesExtremeFiniteStockPrices) {
    const double maximum = std::numeric_limits<double>::max();
    const std::array x = {-maximum, 0.0, maximum};
    const std::array y = {1.0, 0.0, 1.0};
    const auto fit = FitQuadratic(x, y, GetParam());

    ASSERT_TRUE(fit) << fit.error();
    EXPECT_EQ(fit->degree, 2);
    EXPECT_NEAR(fit->Predict(maximum / 2.0), 0.25, 1e-12);
}

TEST_P(PthreadsRegressionTest, UsesMeanWhenAllStockPricesAreIdentical) {
    const std::array x = {36.0, 36.0, 36.0};
    const std::array y = {2.0, 4.0, 9.0};
    const auto fit = FitQuadratic(x, y, GetParam());

    ASSERT_TRUE(fit) << fit.error();
    EXPECT_EQ(fit->degree, 0);
    EXPECT_NEAR(fit->Predict(36.0), 5.0, 1e-12);
    EXPECT_NEAR(fit->Predict(40.0), 5.0, 1e-12);
}

TEST_P(PthreadsRegressionTest, UsesLinearFitForTwoDistinctStockPrices) {
    const std::array x = {1.0, 2.0, 1.0, 2.0};
    const std::array y = {2.0, 4.0, 2.0, 4.0};
    const auto fit = FitQuadratic(x, y, GetParam());

    ASSERT_TRUE(fit) << fit.error();
    EXPECT_EQ(fit->degree, 1);
    EXPECT_NEAR(fit->Predict(1.5), 3.0, 1e-12);
}

TEST_P(PthreadsRegressionTest, SupportsSingleSampleAndExcessThreads) {
    const std::array x = {3.0};
    const std::array y = {7.0};
    const auto fit = FitQuadratic(x, y, GetParam());

    ASSERT_TRUE(fit) << fit.error();
    EXPECT_EQ(fit->degree, 0);
    EXPECT_DOUBLE_EQ(fit->Predict(3.0), 7.0);
}

TEST_P(PthreadsRegressionTest, MatchesSerialOnUnevenNoisySamplesAndIsRepeatable) {
    std::vector<double> x(10007);
    std::vector<double> y(x.size());

    for (std::size_t i = 0; i < x.size(); ++i) {
        const double offset = 0.25 * static_cast<double>(i % 997);
        x[i] = 1e12 + offset;
        y[i] = 2.0 - 0.01 * offset + 0.001 * offset * offset + std::sin(i * 0.7);
    }

    const auto reference = lsm::serial::internal::FitQuadratic(x, y);
    const auto fit = FitQuadratic(x, y, GetParam());
    const auto repeated = FitQuadratic(x, y, GetParam());

    ASSERT_TRUE(reference) << reference.error();
    ASSERT_TRUE(fit) << fit.error();
    ASSERT_TRUE(repeated) << repeated.error();
    EXPECT_EQ(fit->degree, reference->degree);
    EXPECT_DOUBLE_EQ(fit->center, reference->center);
    EXPECT_DOUBLE_EQ(fit->scale, reference->scale);
    EXPECT_EQ(fit->coefficients, repeated->coefficients);

    for (double offset : {-50.0, 0.0, 30.5, 249.0, 300.0}) {
        EXPECT_NEAR(fit->Predict(1e12 + offset), reference->Predict(1e12 + offset), 2e-10);
    }
}

TEST_P(PthreadsRegressionTest, RejectsInvalidSamplesIncludingWorkerChunks) {
    const std::array x = {1.0, 2.0, 3.0, 4.0, 5.0};
    const std::array y = {3.0};

    EXPECT_FALSE(FitQuadratic({}, {}, GetParam()));
    EXPECT_FALSE(FitQuadratic(x, y, GetParam()));

    for (std::size_t i = 0; i < x.size(); ++i) {
        auto invalid = x;
        invalid[i] = std::numeric_limits<double>::quiet_NaN();
        EXPECT_FALSE(FitQuadratic(invalid, x, GetParam()));
        EXPECT_FALSE(FitQuadratic(x, invalid, GetParam()));
        invalid[i] = std::numeric_limits<double>::infinity();
        EXPECT_FALSE(FitQuadratic(invalid, x, GetParam()));
        EXPECT_FALSE(FitQuadratic(x, invalid, GetParam()));
    }
}

TEST_P(PthreadsRegressionTest, RejectsCoefficientOverflow) {
    const std::array x = {1.0, 1.0, 1.0, 1.0};
    const double maximum = std::numeric_limits<double>::max();
    const std::array y = {maximum, maximum, maximum, maximum};

    EXPECT_FALSE(FitQuadratic(x, y, GetParam()));
}

INSTANTIATE_TEST_SUITE_P(ThreadCounts, PthreadsRegressionTest,
                         testing::Values(std::size_t{1}, std::size_t{2}, std::size_t{4},
                                         std::size_t{8}));

TEST(PthreadsRegressionValidationTest, RejectsZeroThreads) {
    const std::array x = {1.0, 2.0, 3.0};
    EXPECT_FALSE(FitQuadratic(x, x, 0));
}

TEST(PthreadsRegressionConcurrencyTest, IndependentFitsCanRunConcurrently) {
    const std::array x = {0.0, 1.0, 2.0, 3.0, 4.0};
    const std::array y = {2.0, 4.0, 12.0, 26.0, 46.0};
    std::vector<std::future<std::expected<QuadraticModel, std::string>>> fits;

    for (int i = 0; i < 4; ++i) {
        fits.push_back(std::async(std::launch::async, [&] { return FitQuadratic(x, y, 4); }));
    }

    for (auto& future : fits) {
        const auto fit = future.get();
        ASSERT_TRUE(fit) << fit.error();
        EXPECT_NEAR(fit->Predict(2.5), 18.25, 1e-12);
    }
}

}  // namespace
}  // namespace lsm::pthreads::internal
