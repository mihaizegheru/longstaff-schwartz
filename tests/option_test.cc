#include "common/option.h"

#include <limits>

#include "gtest/gtest.h"

namespace lsm {
namespace {

TEST(OptionTest, ComputesPutAndCallPayoffs) {
    OptionParameters option{.strike = 40.0};

    EXPECT_DOUBLE_EQ(Payoff(option, 36.0), 4.0);
    EXPECT_DOUBLE_EQ(Payoff(option, 40.0), 0.0);
    EXPECT_DOUBLE_EQ(Payoff(option, 45.0), 0.0);

    option.type = OptionType::kCall;

    EXPECT_DOUBLE_EQ(Payoff(option, 36.0), 0.0);
    EXPECT_DOUBLE_EQ(Payoff(option, 40.0), 0.0);
    EXPECT_DOUBLE_EQ(Payoff(option, 45.0), 5.0);
}

TEST(OptionTest, AcceptsZeroSpotVolatilityMaturityAndNegativeRates) {
    EXPECT_TRUE(ValidateOption({.spot = 0.0,
                                .interest_rate = -0.02,
                                .dividend_yield = -0.01,
                                .volatility = 0.0,
                                .maturity = 0.0}));
}

TEST(OptionTest, RejectsInvalidParameterDomains) {
    EXPECT_FALSE(ValidateOption({.type = static_cast<OptionType>(100)}));
    EXPECT_FALSE(ValidateOption({.spot = -1.0}));
    EXPECT_FALSE(ValidateOption({.strike = 0.0}));
    EXPECT_FALSE(ValidateOption({.strike = -1.0}));
    EXPECT_FALSE(ValidateOption({.volatility = -0.1}));
    EXPECT_FALSE(ValidateOption({.maturity = -1.0}));
}

TEST(OptionTest, RejectsNonfiniteParameters) {
    for (const double invalid :
         {std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::infinity(),
          -std::numeric_limits<double>::infinity()}) {
        EXPECT_FALSE(ValidateOption({.spot = invalid}));
        EXPECT_FALSE(ValidateOption({.strike = invalid}));
        EXPECT_FALSE(ValidateOption({.interest_rate = invalid}));
        EXPECT_FALSE(ValidateOption({.dividend_yield = invalid}));
        EXPECT_FALSE(ValidateOption({.volatility = invalid}));
        EXPECT_FALSE(ValidateOption({.maturity = invalid}));
    }
}

TEST(OptionTest, RejectsUnrepresentableDiscountFactors) {
    EXPECT_FALSE(ValidateOption({.interest_rate = -1000.0}));
    EXPECT_FALSE(ValidateOption({.interest_rate = 1000.0}));
}

}  // namespace
}  // namespace lsm
