#include "implementations/cuda/regression.cuh"

#include <cuda_runtime.h>
#include <math_constants.h>

#include <algorithm>
#include <cfloat>
#include <cstddef>
#include <cstring>
#include <string>

#define LSM_CUDA_TRY(expression)                                                      \
    do {                                                                              \
        if (const cudaError_t lsm_status = (expression); lsm_status != cudaSuccess) { \
            return std::string(#expression ": ") + cudaGetErrorString(lsm_status);    \
        }                                                                             \
    } while (0)

namespace lsm::cuda {
namespace {

constexpr int kThreads = 256;
constexpr int kMaxBlocks = kThreads;

struct FitState {
    double center;
    double scale;
    double threshold;
    double r[3][3];
    double rhs[3];
    double scalar;
    int degree;
    int stopped;
    int nonfinite;
};

__device__ std::size_t FirstIndex() {
    return static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
}

__device__ std::size_t GridStride() {
    return static_cast<std::size_t>(gridDim.x) * blockDim.x;
}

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

__device__ double FinishSum(const double* partial_sums, int partial_count) {
    return BlockSum(threadIdx.x < partial_count ? partial_sums[threadIdx.x] : 0.0);
}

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

struct Extremes {
    double minimum;
    double maximum;
    int nonfinite;
};

__device__ Extremes BlockExtremes(Extremes value) {
    __shared__ double shared_min[kThreads];
    __shared__ double shared_max[kThreads];
    __shared__ int shared_nonfinite[kThreads];

    shared_min[threadIdx.x] = value.minimum;
    shared_max[threadIdx.x] = value.maximum;
    shared_nonfinite[threadIdx.x] = value.nonfinite;
    __syncthreads();

    for (int stride = kThreads / 2; stride > 0; stride /= 2) {
        if (threadIdx.x < stride) {
            shared_min[threadIdx.x] = fmin(shared_min[threadIdx.x], shared_min[threadIdx.x + stride]);
            shared_max[threadIdx.x] = fmax(shared_max[threadIdx.x], shared_max[threadIdx.x + stride]);
            shared_nonfinite[threadIdx.x] |= shared_nonfinite[threadIdx.x + stride];
        }

        __syncthreads();
    }

    return {shared_min[0], shared_max[0], shared_nonfinite[0]};
}

__global__ void MinMaxPartials(const double* stock_prices, const double* targets,
                               std::size_t count, double* partial_min, double* partial_max,
                               int* partial_nonfinite) {
    Extremes local = {CUDART_INF, -CUDART_INF, 0};

    for (std::size_t i = FirstIndex(); i < count; i += GridStride()) {
        const double price = stock_prices[i];

        if (!isfinite(price) || !isfinite(targets[i])) {
            local.nonfinite = 1;
            continue;
        }

        local.minimum = fmin(local.minimum, price);
        local.maximum = fmax(local.maximum, price);
    }

    const Extremes block = BlockExtremes(local);

    if (threadIdx.x == 0) {
        partial_min[blockIdx.x] = block.minimum;
        partial_max[blockIdx.x] = block.maximum;
        partial_nonfinite[blockIdx.x] = block.nonfinite;
    }
}

__global__ void FinishMinMax(const double* partial_min, const double* partial_max,
                             const int* partial_nonfinite, int partial_count, std::size_t count,
                             FitState* state) {
    Extremes local = {CUDART_INF, -CUDART_INF, 0};

    if (threadIdx.x < partial_count) {
        local = {partial_min[threadIdx.x], partial_max[threadIdx.x],
                 partial_nonfinite[threadIdx.x]};
    }

    const Extremes all = BlockExtremes(local);

    if (threadIdx.x != 0) {
        return;
    }

    *state = {};
    state->nonfinite = all.nonfinite;
    state->stopped = all.nonfinite;

    if (all.nonfinite) {
        return;
    }

    state->center = Midpoint(all.minimum, all.maximum);
    state->scale = fmax(all.maximum - state->center, state->center - all.minimum);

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

    for (std::size_t i = FirstIndex(); i < count; i += GridStride()) {
        values[i] = __dsub_rn(values[i], __dmul_rn(projection, basis[i]));
    }
}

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

struct Workspace {
    std::size_t capacity = 0;
    double* stock_prices = nullptr;
    double* targets = nullptr;
    double* columns = nullptr;
    double* pinned_stock_prices = nullptr;
    double* pinned_targets = nullptr;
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

    const std::size_t capacity = std::max(count, 2 * workspace.capacity);

    LSM_CUDA_TRY(cudaFree(workspace.stock_prices));
    LSM_CUDA_TRY(cudaFree(workspace.targets));
    LSM_CUDA_TRY(cudaFree(workspace.columns));
    LSM_CUDA_TRY(cudaFreeHost(workspace.pinned_stock_prices));
    LSM_CUDA_TRY(cudaFreeHost(workspace.pinned_targets));
    workspace.capacity = 0;
    workspace.stock_prices = nullptr;
    workspace.targets = nullptr;
    workspace.columns = nullptr;
    workspace.pinned_stock_prices = nullptr;
    workspace.pinned_targets = nullptr;

    LSM_CUDA_TRY(cudaMalloc(&workspace.stock_prices, capacity * sizeof(double)));
    LSM_CUDA_TRY(cudaMalloc(&workspace.targets, capacity * sizeof(double)));
    LSM_CUDA_TRY(cudaMalloc(&workspace.columns, 3 * capacity * sizeof(double)));
    LSM_CUDA_TRY(cudaMallocHost(&workspace.pinned_stock_prices, capacity * sizeof(double)));
    LSM_CUDA_TRY(cudaMallocHost(&workspace.pinned_targets, capacity * sizeof(double)));
    workspace.capacity = capacity;

    return {};
}

}  // namespace

std::string FactorOnDevice(const double* stock_prices, const double* targets, std::size_t count,
                           QrFactorization& factorization) {
    static Workspace workspace;

    if (auto error = Reserve(workspace, count); !error.empty()) {
        return error;
    }

    const std::size_t bytes = count * sizeof(double);

    std::memcpy(workspace.pinned_stock_prices, stock_prices, bytes);
    LSM_CUDA_TRY(cudaMemcpyAsync(workspace.stock_prices, workspace.pinned_stock_prices, bytes,
                                 cudaMemcpyHostToDevice));
    std::memcpy(workspace.pinned_targets, targets, bytes);
    LSM_CUDA_TRY(cudaMemcpyAsync(workspace.targets, workspace.pinned_targets, bytes,
                                 cudaMemcpyHostToDevice));

    const int blocks = static_cast<int>(
        std::min<std::size_t>(kMaxBlocks, (count + kThreads - 1) / kThreads));
    FitState* state = workspace.state;
    double* const partial_sums = workspace.partial_a;

    MinMaxPartials<<<blocks, kThreads>>>(workspace.stock_prices, workspace.targets, count,
                                         workspace.partial_a, workspace.partial_b,
                                         workspace.partial_flags);
    FinishMinMax<<<1, kThreads>>>(workspace.partial_a, workspace.partial_b,
                                  workspace.partial_flags, blocks, count, state);

    const int column_count = static_cast<int>(std::min<std::size_t>(3, count));

    for (int column = 0; column < column_count; ++column) {
        double* values = workspace.columns + column * count;
        BuildColumn<<<blocks, kThreads>>>(workspace.stock_prices, count, column, state, values);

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
