#include <algorithm>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <random>
#include <string>
#include <string_view>
#include <vector>

#include "implementations/fpga/hls/fit_quadratic_kernel.h"
#include "implementations/fpga/xrt_regression.h"
#include "implementations/serial/regression.h"

namespace {

using Clock = std::chrono::steady_clock;

double ElapsedMs(Clock::time_point start, Clock::time_point end) {
    return std::chrono::duration<double, std::milli>(end - start).count();
}

bool ParseSize(std::string_view text, std::size_t& out) {
    const auto res = std::from_chars(text.data(), text.data() + text.size(), out);
    return res.ec == std::errc{} && res.ptr == text.data() + text.size();
}

}  // namespace

int main(int argc, char* argv[]) {
    std::size_t samples = 25000;
    std::size_t calls = 49;
    lsm::fpga::HostConfig config;

    for (int i = 1; i < argc; ++i) {
        const std::string_view arg = argv[i];
        if (arg == "--mmio") {
            config.use_mmio = true;
        } else if (arg == "--emulate") {
            config.emulate_on_cpu = true;
        } else if (arg == "--xclbin" && i + 1 < argc) {
            config.xclbin_path = argv[++i];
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

    auto fitter = lsm::fpga::FpgaQuadraticFitter::Create(config, samples);
    if (!fitter) {
        std::cerr << "fit_bench: " << fitter.error() << '\n';
        return EXIT_FAILURE;
    }

    std::vector<lsm::fpga::Real> x_cpu(stock_prices.begin(), stock_prices.end());
    std::vector<lsm::fpga::Real> y_cpu(targets.begin(), targets.end());
    const std::uint32_t count_u32 = static_cast<std::uint32_t>(samples);

    // Warm up all three paths once so page faults / instruction caches are settled.
    auto serial_warm = lsm::serial::internal::FitQuadratic(stock_prices, targets);
    if (!serial_warm) {
        std::cerr << "fit_bench: serial warmup failed: " << serial_warm.error() << '\n';
        return EXIT_FAILURE;
    }
    lsm::fpga::QuadraticModelData cpu_ldlt_warm = {};
    FitQuadraticKernel(x_cpu.data(), y_cpu.data(), &cpu_ldlt_warm, count_u32);
    if (cpu_ldlt_warm.valid == 0) {
        std::cerr << "fit_bench: cpu_ldlt warmup failed\n";
        return EXIT_FAILURE;
    }
    auto fpga_warm = fitter->Fit(stock_prices, targets);
    if (!fpga_warm) {
        std::cerr << "fit_bench: fpga warmup failed: " << fpga_warm.error() << '\n';
        return EXIT_FAILURE;
    }
    const auto warm_timings = fitter->timings();

    lsm::serial::internal::QuadraticModel serial_model;
    const auto s_t0 = Clock::now();
    for (std::size_t c = 0; c < calls; ++c) {
        auto res = lsm::serial::internal::FitQuadratic(stock_prices, targets);
        if (!res) {
            std::cerr << "fit_bench: serial fit failed: " << res.error() << '\n';
            return EXIT_FAILURE;
        }
        serial_model = *res;
    }
    const double serial_fit_ms = ElapsedMs(s_t0, Clock::now());

    lsm::fpga::QuadraticModelData cpu_ldlt_model = {};
    const auto c_t0 = Clock::now();
    for (std::size_t c = 0; c < calls; ++c) {
        FitQuadraticKernel(x_cpu.data(), y_cpu.data(), &cpu_ldlt_model, count_u32);
    }
    const double cpu_ldlt_ms = ElapsedMs(c_t0, Clock::now());
    if (cpu_ldlt_model.valid == 0) {
        std::cerr << "fit_bench: cpu_ldlt fit failed\n";
        return EXIT_FAILURE;
    }

    lsm::fpga::QuadraticModelData fpga_model = {};
    const auto f_t0 = Clock::now();
    for (std::size_t c = 0; c < calls; ++c) {
        auto res = fitter->Fit(stock_prices, targets);
        if (!res) {
            std::cerr << "fit_bench: fpga fit failed: " << res.error() << '\n';
            return EXIT_FAILURE;
        }
        fpga_model = *res;
    }
    const double fpga_fit_total_ms = ElapsedMs(f_t0, Clock::now());
    const auto& end_timings = fitter->timings();
    const double kernel_ms = end_timings.kernel_ms - warm_timings.kernel_ms;
    const double sync_to_device_ms = end_timings.sync_to_device_ms - warm_timings.sync_to_device_ms;
    const double sync_from_device_ms =
        end_timings.sync_from_device_ms - warm_timings.sync_from_device_ms;

    const double max_coeff_diff = std::max({
        std::abs(serial_model.coefficients[0] - fpga_model.c0),
        std::abs(serial_model.coefficients[1] - fpga_model.c1),
        std::abs(serial_model.coefficients[2] - fpga_model.c2),
    });

    const double pure_kernel_speedup = kernel_ms > 0.0 ? serial_fit_ms / kernel_ms : 0.0;
    const double with_sync_speedup =
        fpga_fit_total_ms > 0.0 ? serial_fit_ms / fpga_fit_total_ms : 0.0;
    const double algo_cpu_speedup = cpu_ldlt_ms > 0.0 ? serial_fit_ms / cpu_ldlt_ms : 0.0;
    const double hw_only_speedup = kernel_ms > 0.0 ? cpu_ldlt_ms / kernel_ms : 0.0;
    const double hw_with_sync_speedup =
        fpga_fit_total_ms > 0.0 ? cpu_ldlt_ms / fpga_fit_total_ms : 0.0;

    const char* mode_str =
        config.emulate_on_cpu ? "cpu_emulation" : (config.use_mmio ? "mmio" : "xrt");

    std::cout << std::setprecision(12) << "{\"samples\":" << samples << ",\"calls\":" << calls
              << ",\"mode\":\"" << mode_str << "\",\"serial_fit_ms\":" << serial_fit_ms
              << ",\"cpu_ldlt_ms\":" << cpu_ldlt_ms
              << ",\"fpga_fit_total_ms\":" << fpga_fit_total_ms << ",\"kernel_ms\":" << kernel_ms
              << ",\"sync_to_device_ms\":" << sync_to_device_ms
              << ",\"sync_from_device_ms\":" << sync_from_device_ms
              << ",\"pure_kernel_speedup\":" << pure_kernel_speedup
              << ",\"with_sync_speedup\":" << with_sync_speedup
              << ",\"algo_cpu_speedup\":" << algo_cpu_speedup
              << ",\"hw_only_speedup\":" << hw_only_speedup
              << ",\"hw_with_sync_speedup\":" << hw_with_sync_speedup
              << ",\"max_coeff_diff\":" << max_coeff_diff << "}\n";

    return EXIT_SUCCESS;
}
