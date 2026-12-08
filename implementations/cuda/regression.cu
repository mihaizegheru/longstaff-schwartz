#include "implementations/cuda/regression.cuh"

#include <cuda_runtime.h>

namespace lsm::cuda {
namespace {

// Device-resident scalars shared by consecutive kernels, so the host only
// synchronizes once per fit.
struct FitState {
    double center;
    double scale;
    double threshold;
    double r[3][3];
    double rhs[3];
    double scalar;  // Latest projection or norm, consumed by the next kernel.
    int degree;
    int stopped;  // Set once a column is numerically dependent.
    int nonfinite;
};

// TODO: min/max/nonfinite reduction over stock prices and targets.
__global__ void MinMaxPartials(const double* stock_prices, const double* targets,
                               std::size_t count, double* partial_min, double* partial_max,
                               int* partial_nonfinite) {}

// TODO: center (std::midpoint semantics), scale, and threshold.
__global__ void FinishMinMax(const double* partial_min, const double* partial_max,
                             const int* partial_nonfinite, int partial_count, std::size_t count,
                             FitState* state) {}

// TODO: column = 1, z, or z^2.
__global__ void BuildColumn(const double* stock_prices, std::size_t count, int column,
                            const FitState* state, double* values) {}

// TODO: per-block partial sums of a[i] * b[i].
__global__ void DotPartials(const double* a, const double* b, std::size_t count,
                            const FitState* state, double* partial_sums) {}

// TODO: values[i] -= state->scalar * basis[i].
__global__ void SubtractProjection(const double* basis, std::size_t count,
                                   const FitState* state, double* values) {}

// TODO: values[i] /= state->scalar.
__global__ void Normalize(std::size_t count, const FitState* state, double* values) {}

// TODO: finishing kernels for projection, norm, and right-hand side.

}  // namespace

std::string FactorOnDevice(const double* stock_prices, const double* targets, std::size_t count,
                           QrFactorization& factorization) {
    // TODO: workspace, launches, and copy-back.
    return "CUDA regression is not implemented yet";
}

}  // namespace lsm::cuda
