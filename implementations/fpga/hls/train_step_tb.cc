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

#include "implementations/fpga/hls/train_step_kernel.h"
#include "implementations/fpga/hls/types.h"

namespace {

using lsm::fpga::QuadraticModelData;
using lsm::fpga::Real;

constexpr double kAllItmStrike = 1e15;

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

bool ModelsMatch(const QuadraticModelData& hw, const QuadraticModelData& ref, double tol) {
    return hw.valid == ref.valid && hw.degree == ref.degree &&
           NearlyEqual(hw.center, ref.center, tol) && NearlyEqual(hw.scale, ref.scale, tol) &&
           NearlyEqual(hw.c0, ref.c0, tol) && NearlyEqual(hw.c1, ref.c1, tol) &&
           NearlyEqual(hw.c2, ref.c2, tol);
}

void PrintModel(const char* label, const QuadraticModelData& m) {
    std::cerr << std::setprecision(15) << "  " << label << ": valid=" << m.valid
              << " deg=" << m.degree << " c=(" << m.c0 << ", " << m.c1 << ", " << m.c2
              << ") center=" << m.center << " scale=" << m.scale << "\n";
}

struct StepOutput {
    std::vector<Real> cash_out;
    QuadraticModelData model;
};

StepOutput RunKernel(const std::vector<double>& prices, const std::vector<double>& cash_in,
                     double discount, double strike, bool is_put) {
    std::vector<Real> p_hw(prices.begin(), prices.end());
    std::vector<Real> c_hw(cash_in.begin(), cash_in.end());
    StepOutput out;
    out.cash_out.assign(prices.size(), static_cast<Real>(-1.0));
    out.model = {};
    TrainStepKernel(p_hw.data(), c_hw.data(), out.cash_out.data(), &out.model, discount, strike,
                    is_put ? 1u : 0u, static_cast<std::uint32_t>(prices.size()));
    return out;
}

// Regression only: every path is in the money (put with a huge strike) and
// discount = 1, so the kernel fits targets against prices.
bool CheckFit(const std::string& name, const std::vector<double>& x, const std::vector<double>& y,
              double tol) {
    const QuadraticModelData ref = RefFitQuadraticMgs(x, y);
    const StepOutput hw = RunKernel(x, y, 1.0, kAllItmStrike, true);

    if (!ModelsMatch(hw.model, ref, tol) || hw.model.sample_count != x.size()) {
        std::cerr << "[FAIL] " << name << "\n";
        PrintModel("hw", hw.model);
        PrintModel("rf", ref);
        return false;
    }

    std::cout << "[PASS] " << name << " (n=" << x.size() << ", degree=" << hw.model.degree << ")\n";
    return true;
}

// Full step against the serial semantics: MGS QR fit on in-the-money paths and
// fma-based prediction, as in implementations/serial/longstaff_schwartz.cc.
bool CheckStep(const std::string& name, const std::vector<double>& prices,
               const std::vector<double>& cash_in, double discount, double strike, bool is_put,
               double tol) {
    std::vector<double> discounted(prices.size());
    std::vector<double> itm_x;
    std::vector<double> itm_y;

    for (std::size_t p = 0; p < prices.size(); ++p) {
        discounted[p] = cash_in[p] * discount;
        const double exercise = is_put ? strike - prices[p] : prices[p] - strike;

        if (std::max(exercise, 0.0) > 0.0) {
            itm_x.push_back(prices[p]);
            itm_y.push_back(discounted[p]);
        }
    }

    QuadraticModelData ref = {};
    std::vector<double> ref_cash = discounted;

    if (!itm_x.empty()) {
        ref = RefFitQuadraticMgs(itm_x, itm_y);

        for (std::size_t p = 0; p < prices.size(); ++p) {
            const double exercise = std::max(is_put ? strike - prices[p] : prices[p] - strike, 0.0);

            if (exercise == 0.0) {
                continue;
            }

            const double z = (prices[p] - ref.center) / ref.scale;
            const double continuation = std::fma(std::fma(ref.c2, z, ref.c1), z, ref.c0);

            if (exercise >= std::max(0.0, continuation)) {
                ref_cash[p] = exercise;
            }
        }
    }

    const StepOutput hw = RunKernel(prices, cash_in, discount, strike, is_put);
    std::size_t mismatches = 0;

    for (std::size_t p = 0; p < prices.size(); ++p) {
        if (static_cast<double>(hw.cash_out[p]) != ref_cash[p]) {
            ++mismatches;
        }
    }

    const bool model_ok = itm_x.empty() ? hw.model.valid == 0 : ModelsMatch(hw.model, ref, tol);

    if (!model_ok || mismatches != 0 || hw.model.sample_count != itm_x.size() ||
        hw.model.status != 0) {
        std::cerr << "[FAIL] " << name << ": itm=" << hw.model.sample_count << " (ref "
                  << itm_x.size() << "), cash mismatches=" << mismatches
                  << ", status=" << hw.model.status << "\n";
        PrintModel("hw", hw.model);
        PrintModel("rf", ref);
        return false;
    }

    std::cout << "[PASS] " << name << " (n=" << prices.size() << ", itm=" << itm_x.size()
              << ", degree=" << hw.model.degree << ")\n";
    return true;
}

bool CheckOverflowStatus() {
    const StepOutput hw = RunKernel({30.0, 50.0}, {1e308, 1e308}, 10.0, 40.0, true);

    if ((hw.model.status & lsm::fpga::kStatusCashFlowOverflow) == 0) {
        std::cerr << "[FAIL] CashFlowOverflowFlag: status=" << hw.model.status << "\n";
        return false;
    }

    std::cout << "[PASS] CashFlowOverflowFlag\n";
    return true;
}

}  // namespace

int main() {
    bool all_ok = true;
    const double tol = 1e-9;

    all_ok &=
        CheckFit("ExactQuadratic", {0.0, 1.0, 2.0, 3.0, 4.0}, {2.0, 4.0, 12.0, 26.0, 46.0}, tol);
    all_ok &= CheckFit("LargeShiftedSpots", {1e12, 1e12 + 1.0, 1e12 + 2.0, 1e12 + 3.0},
                       {1.0, 4.0, 9.0, 16.0}, tol);
    all_ok &= CheckFit("IdenticalSpotsConstant", {36.0, 36.0, 36.0}, {2.0, 4.0, 9.0}, tol);
    all_ok &= CheckFit("TwoDistinctSpotsLinear", {1.0, 2.0, 1.0, 2.0}, {2.0, 4.0, 2.0, 4.0}, tol);
    all_ok &= CheckFit("SingleSample", {3.0}, {7.0}, tol);

#ifdef LSM_HLS_COSIM
    constexpr std::size_t kCount = 257;
#else
    constexpr std::size_t kCount = 4093;
#endif

    std::mt19937_64 rng(42);
    std::lognormal_distribution<double> spot_dist(std::log(36.0), 0.25);
    std::uniform_real_distribution<double> cash_dist(0.0, 20.0);
    std::vector<double> prices(kCount);
    std::vector<double> cash(kCount);

    for (std::size_t i = 0; i < kCount; ++i) {
        prices[i] = spot_dist(rng);
        cash[i] = rng() % 3 == 0 ? 0.0 : cash_dist(rng);
    }

    const double discount = std::exp(-0.06 * 2.0 / 50.0);
    all_ok &= CheckStep("MonteCarloPutStep", prices, cash, discount, 40.0, true, tol);
    all_ok &= CheckStep("MonteCarloCallStep", prices, cash, discount, 36.0, false, tol);
    all_ok &= CheckStep("NoPathInTheMoney", prices, cash, discount, 1.0, true, tol);
    all_ok &= CheckStep("SinglePathInTheMoney", {30.0, 45.0, 50.0}, {1.0, 2.0, 3.0}, discount, 40.0,
                        true, tol);
    all_ok &= CheckOverflowStatus();

    if (!all_ok) {
        std::cerr << "One or more TrainStepKernel tests FAILED.\n";
        return 1;
    }

    std::cout << "All TrainStepKernel tests PASSED.\n";
    return 0;
}
