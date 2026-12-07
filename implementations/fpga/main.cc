#include <algorithm>
#include <charconv>
#include <cstdlib>
#include <expected>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "common/option.h"
#include "implementations/fpga/longstaff_schwartz.h"
#include "implementations/fpga/xrt_regression.h"

namespace {

struct CommandLineOptions {
    lsm::OptionParameters option;
    lsm::fpga::SimulationConfig simulation;
    lsm::fpga::HostConfig host;

    std::size_t iterations = 1;
    std::size_t warmup = 0;
    bool help = false;
};

constexpr std::string_view kUsage =
    "Usage: fpga [--xclbin PATH | --mmio [--mmio-addr HEX] | --emulate]\n"
    "            [--kernel NAME] [--device N]\n"
    "            [--option put|call] [--spot X] [--strike X]\n"
    "            [--rate X] [--dividend X] [--volatility X] [--maturity X]\n"
    "            [--training-paths N] [--pricing-paths N] [--steps N]\n"
    "            [--seed N] [--iterations N] [--warmup N] [--help]\n"
    "Defaults: put, spot=36, strike=40, rate=0.06, dividend=0,\n"
    "          volatility=0.2, maturity=1, training/pricing paths=50000,\n"
    "          steps=50, seed=42, iterations=1, warmup=0,\n"
    "          kernel=FitQuadraticKernel, device=0, mmio-addr=0xA0000000.\n";

template <typename T>
std::expected<T, std::string> ParseUnsigned(std::string_view flag, std::string_view text) {
    T value = 0;
    const auto [ptr, ec] = std::from_chars(text.data(), text.data() + text.size(), value);

    if (ec != std::errc() || ptr != text.data() + text.size()) {
        return std::unexpected("invalid integer for " + std::string(flag));
    }

    return value;
}

std::expected<double, std::string> ParseDouble(std::string_view flag, std::string_view text) {
    std::string copy(text);
    char* end = nullptr;
    const double value = std::strtod(copy.c_str(), &end);

    if (end != copy.c_str() + copy.size()) {
        return std::unexpected("invalid floating-point value for " + std::string(flag));
    }

    return value;
}

std::expected<CommandLineOptions, std::string> ParseCommandLine(
    std::span<const std::string_view> args) {
    CommandLineOptions parsed;

    for (std::size_t i = 0; i < args.size(); ++i) {
        const std::string_view flag = args[i];

        if (flag == "--help" || flag == "-h") {
            parsed.help = true;
            return parsed;
        }

        if (flag == "--emulate") {
            parsed.host.emulate_on_cpu = true;
            continue;
        }

        if (flag == "--mmio") {
            parsed.host.use_mmio = true;
            continue;
        }

        if (i + 1 >= args.size()) {
            return std::unexpected("missing value for " + std::string(flag));
        }

        const std::string_view val = args[++i];

        if (flag == "--xclbin") {
            parsed.host.xclbin_path = std::string(val);
        } else if (flag == "--mmio-addr") {
            std::string copy(val);
            char* end = nullptr;
            const unsigned long long addr = std::strtoull(copy.c_str(), &end, 0);

            if (end != copy.c_str() + copy.size()) {
                return std::unexpected("invalid hex/integer address for --mmio-addr");
            }

            parsed.host.mmio_base_addr = static_cast<std::uint64_t>(addr);
        } else if (flag == "--kernel") {
            parsed.host.kernel_name = std::string(val);
        } else if (flag == "--device") {
            auto v = ParseUnsigned<unsigned int>(flag, val);

            if (!v) {
                return std::unexpected(v.error());
            }

            parsed.host.device_index = *v;
        } else if (flag == "--option") {
            if (val == "put") {
                parsed.option.type = lsm::OptionType::kPut;
            } else if (val == "call") {
                parsed.option.type = lsm::OptionType::kCall;
            } else {
                return std::unexpected("option must be 'put' or 'call'");
            }
        } else if (flag == "--spot") {
            auto v = ParseDouble(flag, val);

            if (!v) {
                return std::unexpected(v.error());
            }

            parsed.option.spot = *v;
        } else if (flag == "--strike") {
            auto v = ParseDouble(flag, val);

            if (!v) {
                return std::unexpected(v.error());
            }

            parsed.option.strike = *v;
        } else if (flag == "--rate") {
            auto v = ParseDouble(flag, val);

            if (!v) {
                return std::unexpected(v.error());
            }

            parsed.option.interest_rate = *v;
        } else if (flag == "--dividend") {
            auto v = ParseDouble(flag, val);

            if (!v) {
                return std::unexpected(v.error());
            }

            parsed.option.dividend_yield = *v;
        } else if (flag == "--volatility") {
            auto v = ParseDouble(flag, val);

            if (!v) {
                return std::unexpected(v.error());
            }

            parsed.option.volatility = *v;
        } else if (flag == "--maturity") {
            auto v = ParseDouble(flag, val);

            if (!v) {
                return std::unexpected(v.error());
            }

            parsed.option.maturity = *v;
        } else if (flag == "--training-paths") {
            auto v = ParseUnsigned<std::size_t>(flag, val);

            if (!v) {
                return std::unexpected(v.error());
            }

            parsed.simulation.training_paths = *v;
        } else if (flag == "--pricing-paths") {
            auto v = ParseUnsigned<std::size_t>(flag, val);

            if (!v) {
                return std::unexpected(v.error());
            }

            parsed.simulation.pricing_paths = *v;
        } else if (flag == "--steps") {
            auto v = ParseUnsigned<std::size_t>(flag, val);

            if (!v) {
                return std::unexpected(v.error());
            }

            parsed.simulation.time_steps = *v;
        } else if (flag == "--seed") {
            auto v = ParseUnsigned<std::uint64_t>(flag, val);

            if (!v) {
                return std::unexpected(v.error());
            }

            parsed.simulation.seed = *v;
        } else if (flag == "--iterations") {
            auto v = ParseUnsigned<std::size_t>(flag, val);

            if (!v || *v == 0) {
                return std::unexpected("iterations must be a positive integer");
            }

            parsed.iterations = *v;
        } else if (flag == "--warmup") {
            auto v = ParseUnsigned<std::size_t>(flag, val);

            if (!v) {
                return std::unexpected(v.error());
            }

            parsed.warmup = *v;
        } else {
            return std::unexpected("unknown argument: " + std::string(flag));
        }
    }

    return parsed;
}

}  // namespace

int main(int argc, char* argv[]) {
    std::vector<std::string_view> arguments(argv + 1, argv + argc);
    const auto options = ParseCommandLine(arguments);

    if (!options) {
        std::cerr << "fpga: " << options.error() << '\n' << kUsage;
        return EXIT_FAILURE;
    }

    if (options->help) {
        std::cout << kUsage;
        return EXIT_SUCCESS;
    }

    for (std::size_t i = 0; i < options->warmup; ++i) {
        if (auto result =
                lsm::fpga::PriceAmericanOption(options->option, options->simulation, options->host);
            !result) {
            std::cerr << "fpga: " << result.error() << '\n';
            return EXIT_FAILURE;
        }
    }

    std::vector<double> samples;
    lsm::fpga::StageTimingsMs mean_timings;
    lsm::fpga::PricingResult estimate;

    for (std::size_t i = 0; i < options->iterations; ++i) {
        const auto result =
            lsm::fpga::PriceAmericanOption(options->option, options->simulation, options->host);

        if (!result) {
            std::cerr << "fpga: " << result.error() << '\n';
            return EXIT_FAILURE;
        }

        samples.push_back(result->timings.total_ms);
        mean_timings.simulate_train_ms += result->timings.simulate_train_ms;
        mean_timings.train_ms += result->timings.train_ms;
        mean_timings.sync_to_device_ms += result->timings.sync_to_device_ms;
        mean_timings.kernel_ms += result->timings.kernel_ms;
        mean_timings.sync_from_device_ms += result->timings.sync_from_device_ms;
        mean_timings.simulate_val_ms += result->timings.simulate_val_ms;
        mean_timings.evaluate_ms += result->timings.evaluate_ms;
        estimate = *result;
    }

    const double inv_n = 1.0 / static_cast<double>(samples.size());
    const auto& option = options->option;
    const auto& simulation = options->simulation;

    const char* mode_str = options->host.emulate_on_cpu
                               ? "cpu_emulation"
                               : (options->host.use_mmio ? "mmio" : "xrt");

    std::cout << std::setprecision(17) << "{\"backend\":\"fpga\",\"mode\":\"" << mode_str
              << "\",\"option\":\""
              << (option.type == lsm::OptionType::kPut ? "put" : "call")
              << "\",\"spot\":" << option.spot << ",\"strike\":" << option.strike
              << ",\"rate\":" << option.interest_rate << ",\"dividend\":" << option.dividend_yield
              << ",\"volatility\":" << option.volatility << ",\"maturity\":" << option.maturity
              << ",\"training_paths\":" << simulation.training_paths
              << ",\"pricing_paths\":" << simulation.pricing_paths
              << ",\"steps\":" << simulation.time_steps << ",\"seed\":" << simulation.seed
              << ",\"price\":" << estimate.price
              << ",\"standard_error\":" << estimate.standard_error
              << ",\"european_price\":" << estimate.european_price
              << ",\"early_exercise_fraction\":" << estimate.early_exercise_fraction
              << ",\"iterations\":" << options->iterations << ",\"warmup\":" << options->warmup
              << ",\"min_ms\":" << *std::ranges::min_element(samples) << ",\"mean_ms\":"
              << std::accumulate(samples.begin(), samples.end(), 0.0) * inv_n
              << ",\"simulate_train_ms\":" << mean_timings.simulate_train_ms * inv_n
              << ",\"train_ms\":" << mean_timings.train_ms * inv_n
              << ",\"sync_to_device_ms\":" << mean_timings.sync_to_device_ms * inv_n
              << ",\"kernel_ms\":" << mean_timings.kernel_ms * inv_n
              << ",\"sync_from_device_ms\":" << mean_timings.sync_from_device_ms * inv_n
              << ",\"simulate_val_ms\":" << mean_timings.simulate_val_ms * inv_n
              << ",\"evaluate_ms\":" << mean_timings.evaluate_ms * inv_n << "}\n";

    return EXIT_SUCCESS;
}
