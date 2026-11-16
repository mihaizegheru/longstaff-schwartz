#ifndef LONGSTAFF_SCHWARTZ_IMPLEMENTATIONS_SERIAL_REGRESSION_H_
#define LONGSTAFF_SCHWARTZ_IMPLEMENTATIONS_SERIAL_REGRESSION_H_

#include <array>
#include <expected>
#include <span>
#include <string>

namespace lsm::serial::internal {

// A quadratic in z = (stock_price - center) / scale. Rank-deficient fits
// automatically use a linear or constant polynomial instead.
struct QuadraticModel {
    std::array<double, 3> coefficients = {};
    double center = 0.0;
    double scale = 1.0;
    int degree = 0;

    [[nodiscard]] double Predict(double stock_price) const;
};

// Uses twice-orthogonalized QR, avoiding the condition-number squaring of
// normal equations. Samples must be nonempty, finite, and equally sized.
[[nodiscard]] std::expected<QuadraticModel, std::string> FitQuadratic(
    std::span<const double> stock_prices, std::span<const double> targets);

}  // namespace lsm::serial::internal

#endif  // LONGSTAFF_SCHWARTZ_IMPLEMENTATIONS_SERIAL_REGRESSION_H_
