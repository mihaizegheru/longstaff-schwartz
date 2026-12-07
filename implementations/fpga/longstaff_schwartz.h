#ifndef LONGSTAFF_SCHWARTZ_IMPLEMENTATIONS_FPGA_LONGSTAFF_SCHWARTZ_H_
#define LONGSTAFF_SCHWARTZ_IMPLEMENTATIONS_FPGA_LONGSTAFF_SCHWARTZ_H_

#include <cstddef>
#include <cstdint>
#include <expected>
#include <string>

#include "common/option.h"
#include "implementations/fpga/xrt_regression.h"

namespace lsm::fpga {

struct SimulationConfig {
    std::size_t training_paths = 50000;
    std::size_t pricing_paths = 50000;
    std::size_t time_steps = 50;
    std::uint64_t seed = 42;
};

struct StageTimingsMs {
    double simulate_train_ms = 0.0;
    double train_ms = 0.0;
    double sync_to_device_ms = 0.0;
    double kernel_ms = 0.0;
    double sync_from_device_ms = 0.0;
    double simulate_val_ms = 0.0;
    double evaluate_ms = 0.0;
    double total_ms = 0.0;
};

struct PricingResult {
    double price = 0.0;
    double standard_error = 0.0;
    double european_price = 0.0;
    double early_exercise_fraction = 0.0;
    StageTimingsMs timings;
};

// Mirrors implementations/serial/longstaff_schwartz.h::PriceAmericanOption,
// offloading FitQuadratic in TrainExercisePolicy to FitQuadraticKernel on PL.
[[nodiscard]] std::expected<PricingResult, std::string> PriceAmericanOption(
    const OptionParameters& option, const SimulationConfig& sim_config,
    const HostConfig& host_config);

}  // namespace lsm::fpga

#endif  // LONGSTAFF_SCHWARTZ_IMPLEMENTATIONS_FPGA_LONGSTAFF_SCHWARTZ_H_
