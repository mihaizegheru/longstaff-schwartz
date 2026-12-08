#include "implementations/cuda/regression.cuh"

#include <cuda_runtime.h>
#include <math_constants.h>

#include <algorithm>
#include <cfloat>
#include <cstddef>
#include <string>

// Mirrors implementations/serial/regression.cc step for step: every O(n) loop
// becomes a kernel, and the 3x3 bookkeeping stays in device memory so the host
// synchronizes once per fit. Sums use a fixed launch shape and a fixed
// reduction tree, so repeated fits of the same data are bitwise reproducible.
// Results agree with the serial fit up to summation order.

// Returns a description of the failing CUDA call from the enclosing function.
#define LSM_CUDA_TRY(expression)                                                     \
    do {                                                                             \
        if (const cudaError_t lsm_status = (expression); lsm_status != cudaSuccess) { \
            return std::string(#expression ": ") + cudaGetErrorString(lsm_status);   \
        }                                                                            \
    } while (0)

namespace lsm::cuda {
namespace {

// Partial sums from at most kMaxBlocks blocks are finished by one block of
// kThreads threads, so the two must match.
constexpr int kThreads = 256;
constexpr int kMaxBlocks = kThreads;

// Device-resident scalars shared by consecutive kernels.
struct FitState {
    double center;
    double scale;
    double threshold;
    double r[3][3];
    double rhs[3];
    double scalar;  // Latest projection or norm, consumed by the next kernel.
    int degree;
    int stopped;  // Set once a column is numerically dependent; later kernels exit.
    int nonfinite;
};

__device__ std::size_t FirstIndex() {
    return static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
}

__device__ std::size_t GridStride() {
    return static_cast<std::size_t>(gridDim.x) * blockDim.x;
}

// Tree sum over one block. Every thread must call it; thread 0 gets the total.
__device__ double BlockSum(double value) {
    __shared__ double shared[kThreads];
    shared[threadIdx.x] = value;
    __syncthreads();

    for (int stride = kThreads / 2; stride > 0; stride /= 2) {
        if (threadIdx.x < stride) {
            shared[threadIdx.x] += shared[threadIdx.x + stride];
        }

        __syncthreads();
    }

    return shared[0];
}

// Sum of the partials written by DotPartials, in a fixed order.
__device__ double FinishSum(const double* partial_sums, int partial_count) {
    return BlockSum(threadIdx.x < partial_count ? partial_sums[threadIdx.x] : 0.0);
}

// libstdc++'s std::midpoint for doubles, so centers match the serial fit.
__device__ double Midpoint(double a, double b) {
    constexpr double kLow = DBL_MIN * 2.0;
    constexpr double kHigh = DBL_MAX / 2.0;
    const double abs_a = fabs(a);
    const double abs_b = fabs(b);

    if (abs_a <= kHigh && abs_b <= kHigh) {
        return (a + b) / 2.0;
    }

    if (abs_a < kLow) {
        return a + b / 2.0;
    }

    if (abs_b < kLow) {
        return a / 2.0 + b;
    }

    return a / 2.0 + b / 2.0;
}

__global__ void MinMaxPartials(const double* stock_prices, const double* targets,
                               std::size_t count, double* partial_min, double* partial_max,
                               int* partial_nonfinite) {
    __shared__ double shared_min[kThreads];
    __shared__ double shared_max[kThreads];
    __shared__ int shared_nonfinite[kThreads];

    double minimum = CUDART_INF;
    double maximum = -CUDART_INF;
    int nonfinite = 0;

    for (std::size_t i = FirstIndex(); i < count; i += GridStride()) {
        const double price = stock_prices[i];

        if (!isfinite(price) || !isfinite(targets[i])) {
            nonfinite = 1;
            continue;
        }

        minimum = fmin(minimum, price);
        maximum = fmax(maximum, price);
    }

    shared_min[threadIdx.x] = minimum;
    shared_max[threadIdx.x] = maximum;
    shared_nonfinite[threadIdx.x] = nonfinite;
    __syncthreads();

    for (int stride = kThreads / 2; stride > 0; stride /= 2) {
        if (threadIdx.x < stride) {
            shared_min[threadIdx.x] = fmin(shared_min[threadIdx.x], shared_min[threadIdx.x + stride]);
            shared_max[threadIdx.x] = fmax(shared_max[threadIdx.x], shared_max[threadIdx.x + stride]);
            shared_nonfinite[threadIdx.x] |= shared_nonfinite[threadIdx.x + stride];
        }

        __syncthreads();
    }

    if (threadIdx.x == 0) {
        partial_min[blockIdx.x] = shared_min[0];
        partial_max[blockIdx.x] = shared_max[0];
        partial_nonfinite[blockIdx.x] = shared_nonfinite[0];
    }
}

// One thread: combines the partials and initializes the fit state.
__global__ void FinishMinMax(const double* partial_min, const double* partial_max,
                             const int* partial_nonfinite, int partial_count, std::size_t count,
                             FitState* state) {
    double minimum = CUDART_INF;
    double maximum = -CUDART_INF;
    int nonfinite = 0;

    for (int block = 0; block < partial_count; ++block) {
        minimum = fmin(minimum, partial_min[block]);
        maximum = fmax(maximum, partial_max[block]);
        nonfinite |= partial_nonfinite[block];
    }

    *state = {};
    state->nonfinite = nonfinite;
    state->stopped = nonfinite;

    if (nonfinite) {
        return;
    }

    state->center = Midpoint(minimum, maximum);
    state->scale = fmax(maximum - state->center, state->center - minimum);

    if (state->scale == 0.0) {
        state->scale = 1.0;
    }

    state->threshold = 64.0 * DBL_EPSILON * sqrt(static_cast<double>(count));
}

__global__ void BuildColumn(const double* stock_prices, std::size_t count, int column,
                            const FitState* state, double* values) {
    if (state->stopped) {
        return;
    }

    const double center = state->center;
    const double scale = state->scale;

    for (std::size_t i = FirstIndex(); i < count; i += GridStride()) {
        const double z = (stock_prices[i] - center) / scale;
        values[i] = column == 0 ? 1.0 : (column == 1 ? z : z * z);
    }
}

__global__ void DotPartials(const double* a, const double* b, std::size_t count,
                            const FitState* state, double* partial_sums) {
    if (state->stopped) {
        return;
    }

    double sum = 0.0;

    for (std::size_t i = FirstIndex(); i < count; i += GridStride()) {
        sum = fma(a[i], b[i], sum);
    }

    sum = BlockSum(sum);

    if (threadIdx.x == 0) {
        partial_sums[blockIdx.x] = sum;
    }
}

// One block: r[previous][column] accumulates the projection, as in the serial
// reorthogonalization.
__global__ void FinishProjection(const double* partial_sums, int partial_count, int previous,
                                 int column, FitState* state) {
    if (state->stopped) {
        return;
    }

    const double projection = FinishSum(partial_sums, partial_count);

    if (threadIdx.x == 0) {
        state->r[previous][column] += projection;
        state->scalar = projection;
    }
}

__global__ void SubtractProjection(const double* basis, std::size_t count, const FitState* state,
                                   double* values) {
    if (state->stopped) {
        return;
    }

    const double projection = state->scalar;

    // Separate rounding, without contraction to fma, matches the serial update.
    for (std::size_t i = FirstIndex(); i < count; i += GridStride()) {
        values[i] = __dsub_rn(values[i], __dmul_rn(projection, basis[i]));
    }
}

// One block: stops the fit when the column is numerically dependent.
__global__ void FinishNorm(const double* partial_sums, int partial_count, int column,
                           FitState* state) {
    if (state->stopped) {
        return;
    }

    const double norm = sqrt(FinishSum(partial_sums, partial_count));

    if (threadIdx.x != 0) {
        return;
    }

    if (norm <= state->threshold) {
        state->stopped = 1;
        return;
    }

    state->r[column][column] = norm;
    state->scalar = norm;
}

__global__ void Normalize(std::size_t count, const FitState* state, double* values) {
    if (state->stopped) {
        return;
    }

    const double norm = state->scalar;

    for (std::size_t i = FirstIndex(); i < count; i += GridStride()) {
        values[i] /= norm;
    }
}

// One block: rhs[column] = q_column . targets; the column is accepted.
__global__ void FinishRhs(const double* partial_sums, int partial_count, int column,
                          FitState* state) {
    if (state->stopped) {
        return;
    }

    const double rhs = FinishSum(partial_sums, partial_count);

    if (threadIdx.x == 0) {
        state->rhs[column] = rhs;
        state->degree = column;
    }
}

// Device buffers reused across fits and grown on demand. Intentionally never
// freed: process exit releases them, avoiding CUDA calls during static
// destruction.
struct Workspace {
    std::size_t capacity = 0;
    double* stock_prices = nullptr;
    double* targets = nullptr;
    double* columns = nullptr;  // Three columns of length capacity.
    double* partial_a = nullptr;
    double* partial_b = nullptr;
    int* partial_flags = nullptr;
    FitState* state = nullptr;
};

std::string Reserve(Workspace& workspace, std::size_t count) {
    if (workspace.state == nullptr) {
        LSM_CUDA_TRY(cudaMalloc(&workspace.partial_a, kMaxBlocks * sizeof(double)));
        LSM_CUDA_TRY(cudaMalloc(&workspace.partial_b, kMaxBlocks * sizeof(double)));
        LSM_CUDA_TRY(cudaMalloc(&workspace.partial_flags, kMaxBlocks * sizeof(int)));
        LSM_CUDA_TRY(cudaMalloc(&workspace.state, sizeof(FitState)));
    }

    if (count <= workspace.capacity) {
        return {};
    }

    LSM_CUDA_TRY(cudaFree(workspace.stock_prices));
    LSM_CUDA_TRY(cudaFree(workspace.targets));
    LSM_CUDA_TRY(cudaFree(workspace.columns));
    workspace.capacity = 0;

    LSM_CUDA_TRY(cudaMalloc(&workspace.stock_prices, count * sizeof(double)));
    LSM_CUDA_TRY(cudaMalloc(&workspace.targets, count * sizeof(double)));
    LSM_CUDA_TRY(cudaMalloc(&workspace.columns, 3 * count * sizeof(double)));
    workspace.capacity = count;

    return {};
}

}  // namespace

std::string FactorOnDevice(const double* stock_prices, const double* targets, std::size_t count,
                           QrFactorization& factorization) {
    static Workspace workspace;

    if (auto error = Reserve(workspace, count); !error.empty()) {
        return error;
    }

    LSM_CUDA_TRY(cudaMemcpy(workspace.stock_prices, stock_prices, count * sizeof(double),
                            cudaMemcpyHostToDevice));
    LSM_CUDA_TRY(cudaMemcpy(workspace.targets, targets, count * sizeof(double),
                            cudaMemcpyHostToDevice));

    const int blocks = static_cast<int>(
        std::min<std::size_t>(kMaxBlocks, (count + kThreads - 1) / kThreads));
    FitState* state = workspace.state;
    double* const partial_sums = workspace.partial_a;

    MinMaxPartials<<<blocks, kThreads>>>(workspace.stock_prices, workspace.targets, count,
                                         workspace.partial_a, workspace.partial_b,
                                         workspace.partial_flags);
    FinishMinMax<<<1, 1>>>(workspace.partial_a, workspace.partial_b, workspace.partial_flags,
                           blocks, count, state);

    const int column_count = static_cast<int>(std::min<std::size_t>(3, count));

    for (int column = 0; column < column_count; ++column) {
        double* values = workspace.columns + column * count;
        BuildColumn<<<blocks, kThreads>>>(workspace.stock_prices, count, column, state, values);

        // A second pass restores orthogonality for nearly dependent columns.
        for (int pass = 0; pass < 2; ++pass) {
            for (int previous = 0; previous < column; ++previous) {
                const double* basis = workspace.columns + previous * count;
                DotPartials<<<blocks, kThreads>>>(basis, values, count, state, partial_sums);
                FinishProjection<<<1, kThreads>>>(partial_sums, blocks, previous, column, state);
                SubtractProjection<<<blocks, kThreads>>>(basis, count, state, values);
            }
        }

        DotPartials<<<blocks, kThreads>>>(values, values, count, state, partial_sums);
        FinishNorm<<<1, kThreads>>>(partial_sums, blocks, column, state);
        Normalize<<<blocks, kThreads>>>(count, state, values);

        DotPartials<<<blocks, kThreads>>>(values, workspace.targets, count, state, partial_sums);
        FinishRhs<<<1, kThreads>>>(partial_sums, blocks, column, state);
    }

    LSM_CUDA_TRY(cudaGetLastError());

    // Synchronizes with all launches above.
    FitState result;
    LSM_CUDA_TRY(cudaMemcpy(&result, state, sizeof(FitState), cudaMemcpyDeviceToHost));

    factorization = {};
    factorization.finite_samples = result.nonfinite == 0;
    factorization.center = result.center;
    factorization.scale = result.scale;
    factorization.degree = result.degree;

    for (int row = 0; row < 3; ++row) {
        factorization.rhs[row] = result.rhs[row];

        for (int column = 0; column < 3; ++column) {
            factorization.r[row][column] = result.r[row][column];
        }
    }

    return {};
}

}  // namespace lsm::cuda
