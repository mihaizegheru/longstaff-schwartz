#ifndef LONGSTAFF_SCHWARTZ_IMPLEMENTATIONS_FPGA_STEP_RUNNER_H_
#define LONGSTAFF_SCHWARTZ_IMPLEMENTATIONS_FPGA_STEP_RUNNER_H_

#include <cstddef>
#include <cstdint>
#include <expected>
#include <memory>
#include <span>
#include <string>

#include "implementations/fpga/hls/types.h"

namespace lsm::fpga {

struct HostConfig {
    bool use_mmio = false;
    std::uint64_t mmio_base_addr = 0xA0000000ULL;
    bool emulate_on_cpu = false;
};

struct StepParameters {
    double discount = 1.0;
    double strike = 0.0;
    bool is_put = true;
};

struct KernelTimingsMs {
    // Copying price columns into CMA. On the PL this overlaps the previous step.
    double copy_ms = 0.0;
    // From kernel start to completion (on the CPU: the kernel call).
    double kernel_ms = 0.0;
    // Read barrier and result read.
    double sync_from_device_ms = 0.0;
};

// Runs TrainStepKernel once per backward-induction step, on the PL (--mmio) or
// compiled for the CPU (--emulate). Owns two cash-flow buffers that swap after
// every step and, on the PL, two price buffers so the next price column is copied
// while the current step runs.
class TrainStepRunner {
public:
    static std::expected<TrainStepRunner, std::string> Create(const HostConfig& config,
                                                              std::size_t path_count,
                                                              const StepParameters& params);

    TrainStepRunner(TrainStepRunner&&) noexcept;
    TrainStepRunner& operator=(TrainStepRunner&&) noexcept;
    ~TrainStepRunner();

    // Cash flows for the next Step (its input); after Step, its output.
    [[nodiscard]] std::span<Real> cash_flows();

    // Runs one step on prices. next_prices (may be empty) is the column the
    // following Step will use; on the PL it is copied while this step runs.
    [[nodiscard]] std::expected<QuadraticModelData, std::string> Step(
        std::span<const double> prices, std::span<const double> next_prices);

    [[nodiscard]] const KernelTimingsMs& timings() const {
        return timings_;
    }

private:
    struct Impl;
    explicit TrainStepRunner(std::unique_ptr<Impl> impl);

    std::unique_ptr<Impl> impl_;
    KernelTimingsMs timings_;
};

}  // namespace lsm::fpga

#endif  // LONGSTAFF_SCHWARTZ_IMPLEMENTATIONS_FPGA_STEP_RUNNER_H_
