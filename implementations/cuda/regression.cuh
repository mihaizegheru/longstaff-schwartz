#ifndef LONGSTAFF_SCHWARTZ_IMPLEMENTATIONS_CUDA_REGRESSION_CUH_
#define LONGSTAFF_SCHWARTZ_IMPLEMENTATIONS_CUDA_REGRESSION_CUH_

// Host interface to the GPU regression. Plain C++17 with no CUDA syntax, so
// both nvcc (regression.cu) and the C++23 host compiler (regression.cc) can
// include it.

#include <cstddef>
#include <string>

namespace lsm::cuda {

// Twice-orthogonalized modified Gram-Schmidt QR of the columns 1, z, z^2 with
// z = (stock_price - center) / scale, matching the serial FitQuadratic.
struct QrFactorization {
    double center = 0.0;
    double scale = 1.0;

    // r is upper triangular; rhs = Q^T targets. Rows and columns past degree
    // are unused.
    double r[3][3] = {};
    double rhs[3] = {};

    // Last accepted column: 0 constant, 1 linear, 2 quadratic.
    int degree = 0;

    // False when any stock price or target is NaN or infinite.
    bool finite_samples = true;
};

// Factors count >= 1 samples already resident in host memory. Returns an empty
// string on success, otherwise a CUDA error description.
std::string FactorOnDevice(const double* stock_prices, const double* targets, std::size_t count,
                           QrFactorization& factorization);

}  // namespace lsm::cuda

#endif  // LONGSTAFF_SCHWARTZ_IMPLEMENTATIONS_CUDA_REGRESSION_CUH_
