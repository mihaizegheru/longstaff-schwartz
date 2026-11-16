#include "implementations/serial/regression.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <numeric>
#include <vector>

namespace lsm::serial::internal {

double QuadraticModel::Predict(double stock_price) const {
    const double z = (stock_price - center) / scale;
    return std::fma(std::fma(coefficients[2], z, coefficients[1]), z, coefficients[0]);
}

std::expected<QuadraticModel, std::string> FitQuadratic(std::span<const double> stock_prices,
                                                        std::span<const double> targets) {
    if (stock_prices.empty() || stock_prices.size() != targets.size()) {
        return std::unexpected("regression needs nonempty, equally sized samples");
    }

    const auto finite = [](double value) { return std::isfinite(value); };

    if (!std::ranges::all_of(stock_prices, finite) || !std::ranges::all_of(targets, finite)) {
        return std::unexpected("regression samples must be finite");
    }

    const auto [minimum, maximum] = std::ranges::minmax(stock_prices);
    QuadraticModel model;
    model.center = std::midpoint(minimum, maximum);
    model.scale = std::max(maximum - model.center, model.center - minimum);

    if (model.scale == 0.0)
        model.scale = 1.0;

    const std::size_t count = stock_prices.size();
    std::array<std::vector<double>, 3> q;
    std::array<std::array<double, 3>, 3> r = {};
    std::array<double, 3> rhs = {};
    const double threshold =
        64.0 * std::numeric_limits<double>::epsilon() * std::sqrt(static_cast<double>(count));
    const int column_count = static_cast<int>(std::min<std::size_t>(3, count));

    for (int column = 0; column < column_count; ++column) {
        auto& values = q[column];
        values.resize(count);

        for (std::size_t i = 0; i < count; ++i) {
            const double z = (stock_prices[i] - model.center) / model.scale;
            values[i] = column == 0 ? 1.0 : (column == 1 ? z : z * z);
        }

        // A second pass restores orthogonality for nearly dependent columns.
        for (int pass = 0; pass < 2; ++pass) {
            for (int previous = 0; previous < column; ++previous) {
                const double projection =
                    std::inner_product(q[previous].begin(), q[previous].end(), values.begin(), 0.0);
                r[previous][column] += projection;

                for (std::size_t i = 0; i < count; ++i) {
                    values[i] -= projection * q[previous][i];
                }
            }
        }

        const double norm =
            std::sqrt(std::inner_product(values.begin(), values.end(), values.begin(), 0.0));

        if (norm <= threshold)
            break;

        r[column][column] = norm;

        for (double& value : values)
            value /= norm;

        rhs[column] = std::inner_product(values.begin(), values.end(), targets.begin(), 0.0);
        model.degree = column;
    }

    for (int row = model.degree; row >= 0; --row) {
        double value = rhs[row];

        for (int column = row + 1; column <= model.degree; ++column) {
            value -= r[row][column] * model.coefficients[column];
        }

        model.coefficients[row] = value / r[row][row];
    }

    if (!std::ranges::all_of(model.coefficients, finite)) {
        return std::unexpected("regression coefficients overflowed");
    }

    return model;
}

}  // namespace lsm::serial::internal
