#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <string>
#include <vector>

#include "implementations/fpga/hls/fit_quadratic_kernel.h"
#include "implementations/fpga/hls/types.h"

namespace {

using lsm::fpga::QuadraticModelData;
using lsm::fpga::Real;

// Mirrors implementations/serial/regression.cc (twice-orthogonalized MGS QR).
QuadraticModelData RefFitQuadraticMgs(const std::vector<double>& stock_prices,
                                      const std::vector<double>& targets) {
    const auto minmax = std::minmax_element(stock_prices.begin(), stock_prices.end());
    const double minimum = *minmax.first;
    const double maximum = *minmax.second;

    QuadraticModelData model = {};
    model.center = minimum + 0.5 * (maximum - minimum);
    model.scale = std::max(maximum - model.center, model.center - minimum);

    if (model.scale == 0.0) {
        model.scale = 1.0;
    }

    const std::size_t count = stock_prices.size();
    std::array<std::vector<double>, 3> q;
    std::array<std::array<double, 3>, 3> r = {};
    std::array<double, 3> rhs = {};
    const double threshold =
        64.0 * std::numeric_limits<double>::epsilon() * std::sqrt(static_cast<double>(count));
    const int column_count = static_cast<int>(std::min<std::size_t>(3, count));
    int degree = 0;

    for (int col = 0; col < column_count; ++col) {
        auto& values = q[col];
        values.resize(count);

        for (std::size_t i = 0; i < count; ++i) {
            const double z = (stock_prices[i] - model.center) / model.scale;
            values[i] = col == 0 ? 1.0 : (col == 1 ? z : z * z);
        }

        for (int pass = 0; pass < 2; ++pass) {
            for (int prev = 0; prev < col; ++prev) {
                const double proj =
                    std::inner_product(q[prev].begin(), q[prev].end(), values.begin(), 0.0);
                r[prev][col] += proj;

                for (std::size_t i = 0; i < count; ++i) {
                    values[i] -= proj * q[prev][i];
                }
            }
        }

        const double norm =
            std::sqrt(std::inner_product(values.begin(), values.end(), values.begin(), 0.0));

        if (norm <= threshold) {
            break;
        }

        r[col][col] = norm;

        for (double& v : values) {
            v /= norm;
        }

        rhs[col] = std::inner_product(values.begin(), values.end(), targets.begin(), 0.0);
        degree = col;
    }

    std::array<double, 3> coeffs = {0.0, 0.0, 0.0};

    for (int row = degree; row >= 0; --row) {
        double value = rhs[row];

        for (int col = row + 1; col <= degree; ++col) {
            value -= r[row][col] * coeffs[col];
        }

        coeffs[row] = value / r[row][row];
    }

    model.c0 = coeffs[0];
    model.c1 = coeffs[1];
    model.c2 = coeffs[2];
    model.degree = degree;
    model.valid = 1;
    return model;
}

bool NearlyEqual(double a, double b, double tol) {
    const double diff = std::fabs(a - b);
    const double scale = std::max(std::fabs(a), std::fabs(b));
    return diff <= std::max(tol, tol * scale);
}

bool CheckCase(const std::string& name, const std::vector<double>& x_f64,
               const std::vector<double>& y_f64, double tol) {
    const QuadraticModelData ref = RefFitQuadraticMgs(x_f64, y_f64);

    std::vector<Real> x_hw(x_f64.size());
    std::vector<Real> y_hw(y_f64.size());

    for (std::size_t i = 0; i < x_f64.size(); ++i) {
        x_hw[i] = static_cast<Real>(x_f64[i]);
        y_hw[i] = static_cast<Real>(y_f64[i]);
    }

    QuadraticModelData hw = {};
    FitQuadraticKernel(x_hw.data(), y_hw.data(), &hw, static_cast<std::uint32_t>(x_hw.size()));

    if (hw.valid != ref.valid || hw.degree != ref.degree ||
        !NearlyEqual(hw.center, ref.center, tol) || !NearlyEqual(hw.scale, ref.scale, tol) ||
        !NearlyEqual(hw.c0, ref.c0, tol) || !NearlyEqual(hw.c1, ref.c1, tol) ||
        !NearlyEqual(hw.c2, ref.c2, tol)) {
        std::cerr << "[FAIL] " << name << "\n"
                  << std::setprecision(15) << "  hw: deg=" << hw.degree << " c=(" << hw.c0 << ", "
                  << hw.c1 << ", " << hw.c2 << ") center=" << hw.center << " scale=" << hw.scale
                  << "\n"
                  << "  rf: deg=" << ref.degree << " c=(" << ref.c0 << ", " << ref.c1 << ", "
                  << ref.c2 << ") center=" << ref.center << " scale=" << ref.scale << "\n";
        return false;
    }

    std::cout << "[PASS] " << name << " (n=" << x_f64.size() << ", degree=" << hw.degree << ")\n";
    return true;
}

}  // namespace

int main() {
    bool all_ok = true;
    const double tol = 1e-9;

    // 1. Exact quadratic.
    all_ok &= CheckCase("ExactQuadratic", {0.0, 1.0, 2.0, 3.0, 4.0},
                        {2.0, 4.0, 12.0, 26.0, 46.0}, tol);

    // 2. Large shifted stock prices (conditioning test).
    all_ok &= CheckCase("LargeShiftedSpots", {1e12, 1e12 + 1.0, 1e12 + 2.0, 1e12 + 3.0},
                        {1.0, 4.0, 9.0, 16.0}, tol);

    // 3. Identical stock prices -> degree 0 constant fallback.
    all_ok &= CheckCase("IdenticalSpotsConstant", {36.0, 36.0, 36.0}, {2.0, 4.0, 9.0}, tol);

    // 4. Two distinct stock prices -> degree 1 linear fallback.
    all_ok &= CheckCase("TwoDistinctSpotsLinear", {1.0, 2.0, 1.0, 2.0}, {2.0, 4.0, 2.0, 4.0}, tol);

    // 5. Single sample -> degree 0.
    all_ok &= CheckCase("SingleSample", {3.0}, {7.0}, tol);

    // 6. Odd-sized noisy Monte Carlo ITM sample.
    {
#ifdef LSM_HLS_COSIM
        constexpr std::size_t kCount = 257;
#else
        constexpr std::size_t kCount = 4093;
#endif
        std::mt19937_64 rng(42);
        std::uniform_real_distribution<double> spot_dist(15.0, 39.9);
        std::normal_distribution<double> noise(0.0, 1.5);

        std::vector<double> x(kCount);
        std::vector<double> y(kCount);

        for (std::size_t i = 0; i < kCount; ++i) {
            x[i] = spot_dist(rng);
            const double payoff = 40.0 - x[i];
            y[i] = std::max(0.0, 0.85 * payoff + 0.015 * payoff * payoff + noise(rng));
        }

        all_ok &= CheckCase("MonteCarloNoisyQuadratic", x, y, tol);
    }

    if (!all_ok) {
        std::cerr << "One or more FitQuadraticKernel tests FAILED.\n";
        return 1;
    }

    std::cout << "All FitQuadraticKernel tests PASSED.\n";
    return 0;
}
