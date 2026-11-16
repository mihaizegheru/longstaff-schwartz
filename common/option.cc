#include "common/option.h"

#include <algorithm>
#include <cmath>

namespace lsm {

std::expected<void, std::string> ValidateOption(const OptionParameters& option) {
    if (option.type != OptionType::kPut && option.type != OptionType::kCall) {
        return std::unexpected("option type must be put or call");
    }

    if (!std::isfinite(option.spot) || option.spot < 0.0) {
        return std::unexpected("spot must be finite and nonnegative");
    }

    if (!std::isfinite(option.strike) || option.strike <= 0.0) {
        return std::unexpected("strike must be finite and positive");
    }

    if (!std::isfinite(option.interest_rate) || !std::isfinite(option.dividend_yield)) {
        return std::unexpected("interest rate and dividend yield must be finite");
    }

    if (!std::isfinite(option.volatility) || option.volatility < 0.0) {
        return std::unexpected("volatility must be finite and nonnegative");
    }

    if (!std::isfinite(option.maturity) || option.maturity < 0.0) {
        return std::unexpected("maturity must be finite and nonnegative");
    }

    const double discount = std::exp(-option.interest_rate * option.maturity);

    if (!std::isfinite(discount) || discount == 0.0) {
        return std::unexpected("discount factor is outside the representable range");
    }

    return {};
}

double Payoff(const OptionParameters& option, double stock_price) {
    return std::max(
        option.type == OptionType::kPut ? option.strike - stock_price : stock_price - option.strike,
        0.0);
}

}  // namespace lsm
