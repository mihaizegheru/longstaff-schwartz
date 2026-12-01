#include "implementations/pthreads/cli.h"

#include <charconv>
#include <cmath>
#include <system_error>
#include <type_traits>

namespace lsm::pthreads {
namespace {

template <typename T>
std::expected<void, std::string> ReadNumber(std::string_view flag, std::string_view text,
                                            T& value) {
    const auto parsed = std::from_chars(text.data(), text.data() + text.size(), value);

    if (parsed.ec != std::errc{} || parsed.ptr != text.data() + text.size()) {
        return std::unexpected("invalid value for " + std::string(flag));
    }

    if constexpr (std::is_floating_point_v<T>) {
        if (!std::isfinite(value)) {
            return std::unexpected("nonfinite value for " + std::string(flag));
        }
    }

    return {};
}

}  // namespace

std::expected<CommandLineOptions, std::string> ParseCommandLine(
    std::span<const std::string_view> arguments) {
    CommandLineOptions options;

    for (std::size_t i = 0; i < arguments.size(); ++i) {
        const auto flag = arguments[i];

        if (flag == "--help" || flag == "-h") {
            options.help = true;
            continue;
        }

        if (i + 1 == arguments.size()) {
            return std::unexpected("missing value for " + std::string(flag));
        }

        const auto value = arguments[++i];
        std::expected<void, std::string> status;

        if (flag == "--option") {
            if (value != "put" && value != "call") {
                return std::unexpected("--option must be put or call");
            }

            options.option.type = value == "put" ? OptionType::kPut : OptionType::kCall;
        } else if (flag == "--spot") {
            status = ReadNumber(flag, value, options.option.spot);
        } else if (flag == "--strike") {
            status = ReadNumber(flag, value, options.option.strike);
        } else if (flag == "--rate") {
            status = ReadNumber(flag, value, options.option.interest_rate);
        } else if (flag == "--dividend") {
            status = ReadNumber(flag, value, options.option.dividend_yield);
        } else if (flag == "--volatility") {
            status = ReadNumber(flag, value, options.option.volatility);
        } else if (flag == "--maturity") {
            status = ReadNumber(flag, value, options.option.maturity);
        } else if (flag == "--training-paths") {
            status = ReadNumber(flag, value, options.simulation.training_paths);
        } else if (flag == "--pricing-paths") {
            status = ReadNumber(flag, value, options.simulation.pricing_paths);
        } else if (flag == "--steps") {
            status = ReadNumber(flag, value, options.simulation.time_steps);
        } else if (flag == "--seed") {
            status = ReadNumber(flag, value, options.simulation.seed);
        } else if (flag == "--threads") {
            status = ReadNumber(flag, value, options.simulation.thread_count);
        } else if (flag == "--iterations") {
            status = ReadNumber(flag, value, options.iterations);
        } else if (flag == "--warmup") {
            status = ReadNumber(flag, value, options.warmup);
        } else {
            return std::unexpected("unknown option: " + std::string(flag));
        }

        if (!status)
            return std::unexpected(status.error());
    }

    if (auto valid = ValidateOption(options.option); !valid) {
        return std::unexpected(valid.error());
    }

    if (options.simulation.training_paths == 0 || options.simulation.pricing_paths < 2 ||
        options.simulation.time_steps == 0 || options.simulation.thread_count == 0 ||
        options.iterations == 0) {
        return std::unexpected(
            "require training-paths >= 1, pricing-paths >= 2, "
            "steps >= 1, threads >= 1, and iterations >= 1");
    }

    return options;
}

}  // namespace lsm::pthreads
