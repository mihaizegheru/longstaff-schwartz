#ifndef LONGSTAFF_SCHWARTZ_IMPLEMENTATIONS_FPGA_HLS_TRAIN_STEP_KERNEL_H_
#define LONGSTAFF_SCHWARTZ_IMPLEMENTATIONS_FPGA_HLS_TRAIN_STEP_KERNEL_H_

#include <cstdint>

#include "implementations/fpga/hls/types.h"

extern "C" {

// One backward-induction step of Longstaff-Schwartz training, replacing the body
// of the step loop in TrainExercisePolicy (implementations/serial/longstaff_schwartz.cc).
// For every path p, with y = cash_in[p] * discount and exercise = payoff(prices[p]):
//   1. Pass 1: count in-the-money paths and find their price range (center, scale).
//   2. Pass 2: accumulate the 3x3 normal equations over in-the-money paths and
//      solve them with LDLT (degree 2 -> 1 -> 0 fallback), giving the model.
//   3. Pass 3: cash_out[p] = exercise if in the money and exercise >= max(0,
//      continuation(prices[p])), otherwise y.
// Writes the model (valid == 0 if no path is in the money) and overflow status.
// cash_in and cash_out must not overlap.
void TrainStepKernel(const lsm::fpga::Real* prices, const lsm::fpga::Real* cash_in,
                     lsm::fpga::Real* cash_out, lsm::fpga::QuadraticModelData* model_out,
                     double discount, double strike, std::uint32_t is_put,
                     std::uint32_t path_count);

}  // extern "C"

#endif  // LONGSTAFF_SCHWARTZ_IMPLEMENTATIONS_FPGA_HLS_TRAIN_STEP_KERNEL_H_
