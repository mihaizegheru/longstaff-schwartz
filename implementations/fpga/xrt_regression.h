#ifndef LONGSTAFF_SCHWARTZ_IMPLEMENTATIONS_FPGA_XRT_REGRESSION_H_
#define LONGSTAFF_SCHWARTZ_IMPLEMENTATIONS_FPGA_XRT_REGRESSION_H_

#include <cstddef>
#include <cstdint>
#include <expected>
#include <memory>
#include <span>
#include <string>

#include "implementations/fpga/hls/types.h"

namespace lsm::fpga {

struct HostConfig {
    std::string xclbin_path;
    std::string kernel_name = "FitQuadraticKernel";
    unsigned int device_index = 0;
    bool use_mmio = false;
    std::uint64_t mmio_base_addr = 0xA0000000ULL;
    bool emulate_on_cpu = false;
};

struct KernelTimingsMs {
    double sync_to_device_ms = 0.0;
    double kernel_ms = 0.0;
    double sync_from_device_ms = 0.0;
};

// Drop-in FPGA replacement for implementations/serial/regression.cc::FitQuadratic.
// Pre-allocates reusable DMA buffers once for up to max_samples elements.
class FpgaQuadraticFitter {
public:
    static std::expected<FpgaQuadraticFitter, std::string> Create(const HostConfig& config,
                                                                  std::size_t max_samples);

    FpgaQuadraticFitter(FpgaQuadraticFitter&&) noexcept;
    FpgaQuadraticFitter& operator=(FpgaQuadraticFitter&&) noexcept;
    ~FpgaQuadraticFitter();

    // Copies the samples into the kernel input buffers, then calls FitBuffered.
    [[nodiscard]] std::expected<QuadraticModelData, std::string> Fit(
        std::span<const double> stock_prices, std::span<const double> targets);

    // Kernel input buffers with max_samples capacity: CMA in --mmio, XRT buffer
    // objects in --xclbin, host memory in --emulate. Writing samples here
    // directly and calling FitBuffered avoids the copy in Fit.
    [[nodiscard]] std::span<Real> stock_prices_buffer();
    [[nodiscard]] std::span<Real> targets_buffer();

    // Fits the first count samples already written to the input buffers.
    [[nodiscard]] std::expected<QuadraticModelData, std::string> FitBuffered(std::size_t count);

    [[nodiscard]] const KernelTimingsMs& timings() const {
        return timings_;
    }

private:
    struct Impl;
    explicit FpgaQuadraticFitter(std::unique_ptr<Impl> impl);

    std::unique_ptr<Impl> impl_;
    KernelTimingsMs timings_;
};

}  // namespace lsm::fpga

#endif  // LONGSTAFF_SCHWARTZ_IMPLEMENTATIONS_FPGA_XRT_REGRESSION_H_
