// GPU implementation of the serial regression interface. Linked into the CUDA
// binary in place of implementations/serial/regression.cc: the QR factorization
// runs on the device, and the 3x3 back-substitution stays on the host.

#include "implementations/serial/regression.h"

#include <algorithm>
#include <cmath>

#include "implementations/cuda/regression.cuh"

namespace lsm::serial::internal {

// Same evaluation as the serial model, which cannot be linked alongside this
// file because its translation unit also defines FitQuadratic.
double QuadraticModel::Predict(double stock_price) const {
    const double z = (stock_price - center) / scale;
    return std::fma(std::fma(coefficients[2], z, coefficients[1]), z, coefficients[0]);
}

std::expected<QuadraticModel, std::string> FitQuadratic(std::span<const double> stock_prices,
                                                        std::span<const double> targets) {
    if (stock_prices.empty() || stock_prices.size() != targets.size()) {
        return std::unexpected("regression needs nonempty, equally sized samples");
    }

    cuda::QrFactorization factorization;

    if (auto error = cuda::FactorOnDevice(stock_prices.data(), targets.data(),
                                          stock_prices.size(), factorization);
        !error.empty()) {
        return std::unexpected("CUDA regression failed: " + error);
    }

    if (!factorization.finite_samples) {
        return std::unexpected("regression samples must be finite");
    }

    QuadraticModel model;
    model.center = factorization.center;
    model.scale = factorization.scale;
    model.degree = factorization.degree;

    for (int row = model.degree; row >= 0; --row) {
        double value = factorization.rhs[row];

        for (int column = row + 1; column <= model.degree; ++column) {
            value -= factorization.r[row][column] * model.coefficients[column];
        }

        model.coefficients[row] = value / factorization.r[row][row];
    }

    if (!std::ranges::all_of(model.coefficients, [](double value) {
            return std::isfinite(value);
        })) {
        return std::unexpected("regression coefficients overflowed");
    }

    return model;
}

}  // namespace lsm::serial::internal
