// Isolated TrainStepKernel benchmark: the same kernel source compiled for the
// Cortex-A53 (--emulate) versus running on the PL (--mmio). Runs `steps`
// backward-induction steps over `paths` synthetic paths, alternating between two
// price columns so the PL run also exercises the overlapped column copy.
#include <algorithm>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <expected>
#include <iomanip>
#include <iostream>
#include <random>
#include <string>
#include <string_view>
#include <vector>

#include "implementations/fpga/step_runner.h"

namespace {

using Clock = std::chrono::steady_clock;

double ElapsedMs(Clock::time_point start, Clock::time_point end) {
    return std::chrono::duration<double, std::milli>(end - start).count();
}

bool ParseSize(std::string_view text, std::size_t& out) {
    const auto res = std::from_chars(text.data(), text.data() + text.size(), out);
    return res.ec == std::errc{} && res.ptr == text.data() + text.size();
}

struct RunResult {
    lsm::fpga::KernelTimingsMs timings;
    double total_ms = 0.0;
    lsm::fpga::QuadraticModelData model = {};
    std::vector<double> cash_flows;
};

std::expected<RunResult, std::string> Run(const lsm::fpga::HostConfig& config,
                                          const std::vector<double> (&columns)[2],
                                          const std::vector<double>& initial_cash,
                                          std::size_t steps) {
    const lsm::fpga::StepParameters params{
        .discount = std::exp(-0.06 * 2.0 / 150.0), .strike = 40.0, .is_put = true};
    auto runner = lsm::fpga::TrainStepRunner::Create(config, initial_cash.size(), params);

    if (!runner) {
        return std::unexpected(runner.error());
    }

    std::ranges::transform(initial_cash, runner->cash_flows().begin(),
                           [](double v) { return static_cast<lsm::fpga::Real>(v); });

    RunResult result;
    const auto t0 = Clock::now();

    for (std::size_t s = 0; s < steps; ++s) {
        const auto& next = columns[(s + 1) % 2];
        auto model = runner->Step(columns[s % 2], s + 1 < steps ? std::span<const double>(next)
                                                                : std::span<const double>());

        if (!model) {
            return std::unexpected("step failed: " + model.error());
        }

        result.model = *model;
    }

    result.total_ms = ElapsedMs(t0, Clock::now());
    result.timings = runner->timings();
    const auto cash = runner->cash_flows();
    result.cash_flows.assign(cash.begin(), cash.end());
    return result;
}

}  // namespace

int main(int argc, char* argv[]) {
    std::size_t paths = 50000;
    std::size_t steps = 49;
    lsm::fpga::HostConfig pl_config{.use_mmio = true};

    for (int i = 1; i < argc; ++i) {
        const std::string_view arg = argv[i];
        if (arg == "--mmio") {
            pl_config.use_mmio = true;
        } else if (arg == "--paths" && i + 1 < argc) {
            if (!ParseSize(argv[++i], paths) || paths == 0) {
                std::cerr << "step_bench: invalid --paths\n";
                return EXIT_FAILURE;
            }
        } else if (arg == "--steps" && i + 1 < argc) {
            if (!ParseSize(argv[++i], steps) || steps == 0) {
                std::cerr << "step_bench: invalid --steps\n";
                return EXIT_FAILURE;
            }
        } else {
            std::cerr << "step_bench: unknown or incomplete argument: " << arg << '\n';
            return EXIT_FAILURE;
        }
    }

    // Prices around the strike so about 75% of paths are in the money, as in
    // the benchmark put; terminal payoffs as the initial cash flows.
    std::mt19937_64 rng(42);
    std::lognormal_distribution<double> spot_dist(std::log(32.0), 0.3);
    std::vector<double> columns[2] = {std::vector<double>(paths), std::vector<double>(paths)};
    std::vector<double> initial_cash(paths);

    for (std::size_t i = 0; i < paths; ++i) {
        columns[0][i] = spot_dist(rng);
        columns[1][i] = spot_dist(rng);
        initial_cash[i] = std::max(40.0 - spot_dist(rng), 0.0);
    }

    auto cpu = Run({.emulate_on_cpu = true}, columns, initial_cash, steps);
    if (!cpu) {
        std::cerr << "step_bench: cpu " << cpu.error() << '\n';
        return EXIT_FAILURE;
    }
    auto pl = Run(pl_config, columns, initial_cash, steps);
    if (!pl) {
        std::cerr << "step_bench: pl " << pl.error() << '\n';
        return EXIT_FAILURE;
    }

    double max_cash_diff = 0.0;
    for (std::size_t i = 0; i < paths; ++i) {
        max_cash_diff = std::max(max_cash_diff, std::abs(cpu->cash_flows[i] - pl->cash_flows[i]));
    }

    const double max_coeff_diff = std::max({
        std::abs(cpu->model.c0 - pl->model.c0),
        std::abs(cpu->model.c1 - pl->model.c1),
        std::abs(cpu->model.c2 - pl->model.c2),
    });
    const double kernel_speedup =
        pl->timings.kernel_ms > 0.0 ? cpu->timings.kernel_ms / pl->timings.kernel_ms : 0.0;
    const double total_speedup = pl->total_ms > 0.0 ? cpu->total_ms / pl->total_ms : 0.0;
    const double ns_per_path =
        pl->timings.kernel_ms * 1e6 / static_cast<double>(paths) / static_cast<double>(steps);

    std::cout << std::setprecision(12) << "{\"paths\":" << paths << ",\"steps\":" << steps
              << ",\"mode\":\"mmio\",\"cpu_kernel_ms\":" << cpu->timings.kernel_ms
              << ",\"cpu_total_ms\":" << cpu->total_ms << ",\"pl_copy_ms\":" << pl->timings.copy_ms
              << ",\"pl_kernel_ms\":" << pl->timings.kernel_ms
              << ",\"pl_total_ms\":" << pl->total_ms << ",\"pl_ns_per_path\":" << ns_per_path
              << ",\"kernel_speedup\":" << kernel_speedup << ",\"total_speedup\":" << total_speedup
              << ",\"max_coeff_diff\":" << max_coeff_diff
              << ",\"max_cash_flow_diff\":" << max_cash_diff << "}\n";

    return EXIT_SUCCESS;
}
