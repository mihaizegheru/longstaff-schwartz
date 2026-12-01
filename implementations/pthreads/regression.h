#ifndef LONGSTAFF_SCHWARTZ_IMPLEMENTATIONS_PTHREADS_REGRESSION_H_
#define LONGSTAFF_SCHWARTZ_IMPLEMENTATIONS_PTHREADS_REGRESSION_H_

#include <array>
#include <cstddef>
#include <expected>
#include <span>
#include <string>

namespace lsm::pthreads::internal {

// A quadratic in z = (stock_price - center) / scale. Rank-deficient fits
// automatically use a linear or constant polynomial instead.
struct QuadraticModel {
    std::array<double, 3> coefficients = {};
    double center = 0.0;
    double scale = 1.0;
    int degree = 0;

    [[nodiscard]] double Predict(double stock_price) const;
};

// Uses twice-orthogonalized QR with parallel sample loops and dot products.
// Samples must be nonempty, finite, and equally sized; thread_count must be
// positive and is capped at the sample count. One thread runs on the caller.
// The remaining pthread workers are reused for the duration of this fit.
[[nodiscard]] std::expected<QuadraticModel, std::string> FitQuadratic(
    std::span<const double> stock_prices, std::span<const double> targets,
    std::size_t thread_count);

}  // namespace lsm::pthreads::internal

#endif  // LONGSTAFF_SCHWARTZ_IMPLEMENTATIONS_PTHREADS_REGRESSION_H_
