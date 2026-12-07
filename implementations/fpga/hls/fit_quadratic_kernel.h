#ifndef LONGSTAFF_SCHWARTZ_IMPLEMENTATIONS_FPGA_HLS_FIT_QUADRATIC_KERNEL_H_
#define LONGSTAFF_SCHWARTZ_IMPLEMENTATIONS_FPGA_HLS_FIT_QUADRATIC_KERNEL_H_

#include <cstdint>

#include "implementations/fpga/hls/types.h"

extern "C" {

// Vitis HLS top-level kernel replacing implementations/serial/regression.cc::FitQuadratic.
// Fits c0 + c1*z + c2*z^2 where z = (stock_price - center) / scale in [-1, 1]:
//   1. Pass 1: 4-way partitioned min/max over stock_prices (center, scale, inv_scale).
//   2. Pass 2: 8-way partitioned II=1 accumulation of 3x3 normal equations (X^T X, X^T y).
//   3. Scalar 3x3 LDLT solve with rank-deficiency fallback (degree 2 -> 1 -> 0).
void FitQuadraticKernel(const lsm::fpga::Real* stock_prices, const lsm::fpga::Real* targets,
                        lsm::fpga::QuadraticModelData* model_out, std::uint32_t sample_count);

}  // extern "C"

#endif  // LONGSTAFF_SCHWARTZ_IMPLEMENTATIONS_FPGA_HLS_FIT_QUADRATIC_KERNEL_H_
