#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <string_view>
#include <vector>

#include "common/option.h"
#include "implementations/serial/cli.h"
#include "implementations/serial/longstaff_schwartz.h"

int main(int argc, char* argv[]) {
    std::vector<std::string_view> arguments(argv + 1, argv + argc);
    const auto options = lsm::serial::ParseCommandLine(arguments);

    if (!options) {
        std::cerr << "serial: " << options.error() << '\n' << lsm::serial::kUsage;
        return EXIT_FAILURE;
    }

    if (options->help) {
        std::cout << lsm::serial::kUsage;
        return EXIT_SUCCESS;
    }

    for (std::size_t i = 0; i < options->warmup; ++i) {
        if (auto result = lsm::serial::PriceAmericanOption(options->option, options->simulation);
            !result) {
            std::cerr << "serial: " << result.error() << '\n';
            return EXIT_FAILURE;
        }
    }

    std::vector<double> samples;
    lsm::serial::PricingResult estimate;

    for (std::size_t i = 0; i < options->iterations; ++i) {
        const auto start = std::chrono::steady_clock::now();
        const auto result = lsm::serial::PriceAmericanOption(options->option, options->simulation);
        const double elapsed_ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start)
                .count();

        if (!result) {
            std::cerr << "serial: " << result.error() << '\n';
            return EXIT_FAILURE;
        }

        samples.push_back(elapsed_ms);
        estimate = *result;
    }

    const auto& option = options->option;
    const auto& simulation = options->simulation;

    std::cout << std::setprecision(17) << "{\"backend\":\"serial\",\"option\":\""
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
              << std::accumulate(samples.begin(), samples.end(), 0.0) /
                     static_cast<double>(samples.size())
              << "}\n";

    return EXIT_SUCCESS;
}
