#ifndef LONGSTAFF_SCHWARTZ_COMMON_OPTION_H_
#define LONGSTAFF_SCHWARTZ_COMMON_OPTION_H_

#include <expected>
#include <string>

namespace lsm {

enum class OptionType { kPut, kCall };

// Rates are continuously compounded; maturity is measured in years.
struct OptionParameters {
    OptionType type = OptionType::kPut;
    double spot = 36.0;
    double strike = 40.0;
    double interest_rate = 0.06;
    double dividend_yield = 0.0;
    double volatility = 0.2;
    double maturity = 1.0;
};

// Returns a diagnostic for nonfinite or economically invalid parameters.
[[nodiscard]] std::expected<void, std::string> ValidateOption(const OptionParameters& option);

// Requires valid option parameters and a finite, nonnegative stock price.
[[nodiscard]] double Payoff(const OptionParameters& option, double stock_price);

}  // namespace lsm

#endif  // LONGSTAFF_SCHWARTZ_COMMON_OPTION_H_
