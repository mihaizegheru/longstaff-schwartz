#ifndef LONGSTAFF_SCHWARTZ_IMPLEMENTATIONS_CUDA_REGRESSION_CUH_
#define LONGSTAFF_SCHWARTZ_IMPLEMENTATIONS_CUDA_REGRESSION_CUH_

#include <cstddef>
#include <string>

namespace lsm::cuda {

struct QrFactorization {
    double center = 0.0;
    double scale = 1.0;
    double r[3][3] = {};
    double rhs[3] = {};
    int degree = 0;
    bool finite_samples = true;
};

std::string FactorOnDevice(const double* stock_prices, const double* targets, std::size_t count,
                           QrFactorization& factorization);

}  // namespace lsm::cuda

#endif  // LONGSTAFF_SCHWARTZ_IMPLEMENTATIONS_CUDA_REGRESSION_CUH_
