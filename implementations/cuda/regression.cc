// GPU implementation of the serial regression interface. Linked into the CUDA
// binary in place of implementations/serial/regression.cc.

#include "implementations/serial/regression.h"

#include "implementations/cuda/regression.cuh"

namespace lsm::serial::internal {

double QuadraticModel::Predict(double stock_price) const {
    // TODO: same evaluation as the serial model.
    return 0.0;
}

std::expected<QuadraticModel, std::string> FitQuadratic(std::span<const double> stock_prices,
                                                        std::span<const double> targets) {
    // TODO: validate sizes, factor on the device, then back-substitute on the host.
    return std::unexpected("CUDA regression is not implemented yet");
}

}  // namespace lsm::serial::internal
