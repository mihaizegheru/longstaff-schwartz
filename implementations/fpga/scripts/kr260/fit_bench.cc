// Isolated FitQuadraticKernel benchmark: the same kernel source compiled for the
// Cortex-A53 (--emulate) versus running on the PL (--mmio or --xclbin).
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

#include "implementations/fpga/xrt_regression.h"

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
    double fill_ms = 0.0;
    double kernel_ms = 0.0;
    double sync_ms = 0.0;
    double total_ms = 0.0;
    lsm::fpga::QuadraticModelData model = {};
};

// Each call writes the samples into the fitter's input buffers (as the training
// loop does) and then runs the kernel on them.
std::expected<RunResult, std::string> Run(lsm::fpga::FpgaQuadraticFitter& fitter,
                                          const std::vector<double>& stock_prices,
                                          const std::vector<double>& targets, std::size_t calls) {
    const auto x_buf = fitter.stock_prices_buffer();
    const auto y_buf = fitter.targets_buffer();
    const auto fill = [&]() {
        for (std::size_t i = 0; i < stock_prices.size(); ++i) {
            x_buf[i] = static_cast<lsm::fpga::Real>(stock_prices[i]);
            y_buf[i] = static_cast<lsm::fpga::Real>(targets[i]);
        }
    };

    fill();
    if (auto warm = fitter.FitBuffered(stock_prices.size()); !warm) {
        return std::unexpected("warmup failed: " + warm.error());
    }

    const auto start_timings = fitter.timings();
    RunResult result;
    const auto t0 = Clock::now();

    for (std::size_t c = 0; c < calls; ++c) {
        const auto f0 = Clock::now();
        fill();
        result.fill_ms += ElapsedMs(f0, Clock::now());

        auto model = fitter.FitBuffered(stock_prices.size());
        if (!model) {
            return std::unexpected("fit failed: " + model.error());
        }
        result.model = *model;
    }

    result.total_ms = ElapsedMs(t0, Clock::now());
    const auto& end_timings = fitter.timings();
    result.kernel_ms = end_timings.kernel_ms - start_timings.kernel_ms;
    result.sync_ms = (end_timings.sync_to_device_ms - start_timings.sync_to_device_ms) +
                     (end_timings.sync_from_device_ms - start_timings.sync_from_device_ms);
    return result;
}

}  // namespace

int main(int argc, char* argv[]) {
    std::size_t samples = 25000;
    std::size_t calls = 49;
    lsm::fpga::HostConfig pl_config;

    for (int i = 1; i < argc; ++i) {
        const std::string_view arg = argv[i];
        if (arg == "--mmio") {
            pl_config.use_mmio = true;
        } else if (arg == "--xclbin" && i + 1 < argc) {
            pl_config.xclbin_path = argv[++i];
        } else if (arg == "--samples" && i + 1 < argc) {
            if (!ParseSize(argv[++i], samples) || samples == 0) {
                std::cerr << "fit_bench: invalid --samples\n";
                return EXIT_FAILURE;
            }
        } else if (arg == "--calls" && i + 1 < argc) {
            if (!ParseSize(argv[++i], calls) || calls == 0) {
                std::cerr << "fit_bench: invalid --calls\n";
                return EXIT_FAILURE;
            }
        } else {
            std::cerr << "fit_bench: unknown or incomplete argument: " << arg << '\n';
            return EXIT_FAILURE;
        }
    }

    if (!pl_config.use_mmio && pl_config.xclbin_path.empty()) {
        std::cerr << "fit_bench: pass --mmio or --xclbin PATH for the PL run\n";
        return EXIT_FAILURE;
    }

    std::mt19937_64 rng(42);
    std::uniform_real_distribution<double> spot_dist(15.0, 40.0);
    std::normal_distribution<double> noise_dist(0.0, 0.5);

    std::vector<double> stock_prices(samples);
    std::vector<double> targets(samples);
    for (std::size_t i = 0; i < samples; ++i) {
        const double s = spot_dist(rng);
        stock_prices[i] = s;
        targets[i] = std::max(40.0 - s, 0.0) + noise_dist(rng);
    }

    lsm::fpga::HostConfig cpu_config;
    cpu_config.emulate_on_cpu = true;

    auto cpu_fitter = lsm::fpga::FpgaQuadraticFitter::Create(cpu_config, samples);
    if (!cpu_fitter) {
        std::cerr << "fit_bench: cpu: " << cpu_fitter.error() << '\n';
        return EXIT_FAILURE;
    }
    auto pl_fitter = lsm::fpga::FpgaQuadraticFitter::Create(pl_config, samples);
    if (!pl_fitter) {
        std::cerr << "fit_bench: pl: " << pl_fitter.error() << '\n';
        return EXIT_FAILURE;
    }

    auto cpu = Run(*cpu_fitter, stock_prices, targets, calls);
    if (!cpu) {
        std::cerr << "fit_bench: cpu " << cpu.error() << '\n';
        return EXIT_FAILURE;
    }
    auto pl = Run(*pl_fitter, stock_prices, targets, calls);
    if (!pl) {
        std::cerr << "fit_bench: pl " << pl.error() << '\n';
        return EXIT_FAILURE;
    }

    const double max_coeff_diff = std::max({
        std::abs(cpu->model.c0 - pl->model.c0),
        std::abs(cpu->model.c1 - pl->model.c1),
        std::abs(cpu->model.c2 - pl->model.c2),
    });
    const double kernel_speedup = pl->kernel_ms > 0.0 ? cpu->kernel_ms / pl->kernel_ms : 0.0;
    const double total_speedup = pl->total_ms > 0.0 ? cpu->total_ms / pl->total_ms : 0.0;

    std::cout << std::setprecision(12) << "{\"samples\":" << samples << ",\"calls\":" << calls
              << ",\"mode\":\"" << (pl_config.use_mmio ? "mmio" : "xrt") << '"'
              << ",\"cpu_fill_ms\":" << cpu->fill_ms << ",\"cpu_kernel_ms\":" << cpu->kernel_ms
              << ",\"cpu_total_ms\":" << cpu->total_ms << ",\"pl_fill_ms\":" << pl->fill_ms
              << ",\"pl_kernel_ms\":" << pl->kernel_ms << ",\"pl_sync_ms\":" << pl->sync_ms
              << ",\"pl_total_ms\":" << pl->total_ms << ",\"kernel_speedup\":" << kernel_speedup
              << ",\"total_speedup\":" << total_speedup << ",\"max_coeff_diff\":" << max_coeff_diff
              << "}\n";

    return EXIT_SUCCESS;
}
