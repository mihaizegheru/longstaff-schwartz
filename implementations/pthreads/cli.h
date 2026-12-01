#ifndef LONGSTAFF_SCHWARTZ_IMPLEMENTATIONS_PTHREADS_CLI_H_
#define LONGSTAFF_SCHWARTZ_IMPLEMENTATIONS_PTHREADS_CLI_H_

#include <cstddef>
#include <expected>
#include <span>
#include <string>
#include <string_view>

#include "common/option.h"
#include "implementations/pthreads/longstaff_schwartz.h"

namespace lsm::pthreads {

struct CommandLineOptions {
    OptionParameters option;
    SimulationConfig simulation;

    std::size_t iterations = 1;
    std::size_t warmup = 0;
    bool help = false;
};

// Arguments exclude argv[0]. Errors are returned rather than thrown.
[[nodiscard]] std::expected<CommandLineOptions, std::string> ParseCommandLine(
    std::span<const std::string_view> arguments);

inline constexpr std::string_view kUsage =
    "Usage: pthreads [--option put|call] [--spot X] [--strike X]\n"
    "              [--rate X] [--dividend X] [--volatility X] [--maturity X]\n"
    "              [--training-paths N] [--pricing-paths N] [--steps N]\n"
    "              [--seed N] [--threads N] [--iterations N] [--warmup N] [--help]\n"
    "Defaults: put, spot=36, strike=40, rate=0.06, dividend=0,\n"
    "          volatility=0.2, maturity=1, training/pricing paths=50000,\n"
    "          steps=50, seed=42, threads=4, iterations=1, warmup=0.\n"
    "Rates are continuously compounded; maturity is in years.\n";

}  // namespace lsm::pthreads

#endif  // LONGSTAFF_SCHWARTZ_IMPLEMENTATIONS_PTHREADS_CLI_H_
