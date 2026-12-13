#ifndef LONGSTAFF_SCHWARTZ_IMPLEMENTATIONS_FPGA_HLS_TYPES_H_
#define LONGSTAFF_SCHWARTZ_IMPLEMENTATIONS_FPGA_HLS_TYPES_H_

#include <cstdint>

namespace lsm {
namespace fpga {

// Compile-time precision configuration.
// Uses FP64 throughout by default to match the serial reference. Define
// LSM_FPGA_USE_FP32_STORAGE (and optionally LSM_FPGA_USE_FP32_ACCUM) for
// mixed-precision or FP32 synthesis builds.
#ifndef LSM_FPGA_USE_FP32_STORAGE
using Real = double;
#else
using Real = float;
#endif

#ifndef LSM_FPGA_USE_FP32_ACCUM
using Accum = double;
#else
using Accum = float;
#endif

// Partial-reduction bank counts for II=1 pipelining (must be powers of two).
constexpr std::uint32_t kRangePartitions = 4;
constexpr std::uint32_t kPartialSums = 8;

// Default AXI4-Master depths for Vitis HLS RTL co-simulation.
constexpr std::uint32_t kCosimPathsDepth = 4096;
constexpr std::uint32_t kCosimModelDepth = 1;

// TrainStepKernel status bits (QuadraticModelData::status).
constexpr std::uint64_t kStatusCashFlowOverflow = 0x1;
constexpr std::uint64_t kStatusContinuationOverflow = 0x2;

// 64-byte POD written by TrainStepKernel as one 512-bit AXI beat. Layout is
// identical on x86, ARM64 (KR260), and Vitis HLS. valid == 0 means the step
// had no in-the-money paths and no model was fitted.
struct QuadraticModelData {
    double c0;
    double c1;
    double c2;
    double center;
    double scale;
    std::int32_t degree;
    std::int32_t valid;
    std::uint64_t status;
    std::uint64_t sample_count;
};

static_assert(sizeof(QuadraticModelData) == 64, "QuadraticModelData must be 64 bytes");

}  // namespace fpga
}  // namespace lsm

#endif  // LONGSTAFF_SCHWARTZ_IMPLEMENTATIONS_FPGA_HLS_TYPES_H_
