#include <sys/wait.h>
#include <unistd.h>

#include <array>
#include <cerrno>
#include <cstdlib>
#include <initializer_list>
#include <string>
#include <string_view>
#include <vector>

#include "common/option.h"
#include "gtest/gtest.h"
#include "implementations/pthreads/cli.h"

namespace lsm::pthreads {
namespace {

struct ProcessResult {
    int exit_code;
    std::string output;
};

// Launch the Bazel data dependency directly, without a shell. The project
// currently targets Linux, matching the POSIX process API used in this test.
ProcessResult RunPthreads(std::initializer_list<std::string> arguments) {
    std::vector<std::string> storage = {"implementations/pthreads/pthreads"};
    storage.insert(storage.end(), arguments.begin(), arguments.end());
    std::vector<char*> argv;

    for (auto& argument : storage)
        argv.push_back(argument.data());
    argv.push_back(nullptr);
    int descriptors[2];

    if (pipe(descriptors) != 0) {
        ADD_FAILURE() << "pipe failed";
        return {-1, {}};
    }

    const pid_t child = fork();

    if (child == 0) {
        close(descriptors[0]);

        if (dup2(descriptors[1], STDOUT_FILENO) < 0 || dup2(descriptors[1], STDERR_FILENO) < 0) {
            _exit(127);
        }

        close(descriptors[1]);
        execv(argv[0], argv.data());
        _exit(127);
    }

    close(descriptors[1]);

    if (child < 0) {
        close(descriptors[0]);
        ADD_FAILURE() << "fork failed";
        return {-1, {}};
    }

    std::string output;
    std::array<char, 1024> buffer;
    ssize_t count;

    while ((count = read(descriptors[0], buffer.data(), buffer.size())) != 0) {
        if (count < 0) {
            if (errno == EINTR)
                continue;

            ADD_FAILURE() << "read failed";
            break;
        }

        output.append(buffer.data(), static_cast<std::size_t>(count));
    }

    close(descriptors[0]);
    int status = 0;

    while (waitpid(child, &status, 0) < 0) {
        if (errno == EINTR)
            continue;

        ADD_FAILURE() << "waitpid failed";
        return {-1, output};
    }

    return {WIFEXITED(status) ? WEXITSTATUS(status) : -1, output};
}

TEST(CommandLineTest, ParsesMarketSimulationAndBenchmarkParameters) {
    const std::array<std::string_view, 28> arguments = {
        "--option",   "call",  "--spot",           "100",  "--strike",        "95",
        "--rate",     "-0.01", "--dividend",       "0.03", "--volatility",    "0.25",
        "--maturity", "2",     "--training-paths", "1000", "--pricing-paths", "2000",
        "--steps",    "20",    "--seed",           "7",    "--iterations",    "3",
        "--warmup",   "1",     "--threads",        "6"};
    const auto parsed = ParseCommandLine(arguments);

    ASSERT_TRUE(parsed) << parsed.error();

    EXPECT_EQ(parsed->option.type, OptionType::kCall);
    EXPECT_DOUBLE_EQ(parsed->option.spot, 100.0);
    EXPECT_DOUBLE_EQ(parsed->option.strike, 95.0);
    EXPECT_DOUBLE_EQ(parsed->option.interest_rate, -0.01);
    EXPECT_DOUBLE_EQ(parsed->option.dividend_yield, 0.03);
    EXPECT_DOUBLE_EQ(parsed->option.volatility, 0.25);
    EXPECT_DOUBLE_EQ(parsed->option.maturity, 2.0);
    EXPECT_EQ(parsed->simulation.training_paths, 1000);
    EXPECT_EQ(parsed->simulation.pricing_paths, 2000);
    EXPECT_EQ(parsed->simulation.time_steps, 20);
    EXPECT_EQ(parsed->simulation.seed, 7);
    EXPECT_EQ(parsed->iterations, 3);
    EXPECT_EQ(parsed->warmup, 1);
    EXPECT_EQ(parsed->simulation.thread_count, 6);
}

TEST(CommandLineTest, DefaultsAndHelpAreValid) {
    EXPECT_TRUE(ParseCommandLine({}));
    const std::array<std::string_view, 1> arguments = {"--help"};
    const auto parsed = ParseCommandLine(arguments);

    ASSERT_TRUE(parsed) << parsed.error();

    EXPECT_TRUE(parsed->help);
}

TEST(CommandLineTest, RejectsInvalidArguments) {
    for (const auto& arguments : std::vector<std::vector<std::string_view>>{
             {"--unknown", "1"},        {"--spot"},
             {"--option", "asian"},     {"--spot", "nan"},
             {"--spot", "inf"},         {"--spot", "1.2oops"},
             {"--spot", "-1"},          {"--strike", "0"},
             {"--volatility", "-0.1"},  {"--steps", "0"},
             {"--steps", "-1"},         {"--steps", "1.5"},
             {"--training-paths", "0"}, {"--pricing-paths", "1"},
             {"--iterations", "0"},     {"--warmup", "-1"},
             {"--threads", "0"},        {"--threads", "-1"},
             {"--threads", "1.5"},      {"--seed", "18446744073709551616"}}) {
        EXPECT_FALSE(ParseCommandLine(arguments)) << arguments.front();
    }
}

TEST(CommandLineTest, ExecutablePrintsHelpAndRejectsBadArguments) {
    const auto help = RunPthreads({"--help"});

    EXPECT_EQ(help.exit_code, EXIT_SUCCESS) << help.output;
    EXPECT_TRUE(help.output.contains("Usage:"));
    EXPECT_TRUE(help.output.contains("--threads"));
    const auto invalid = RunPthreads({"--pricing-paths", "1"});

    EXPECT_EQ(invalid.exit_code, EXIT_FAILURE);
    EXPECT_TRUE(invalid.output.contains("pricing-paths"));
}

TEST(CommandLineTest, ExecutableReportsPriceAndRepeatedTimings) {
    const auto run = RunPthreads({"--option", "call", "--spot", "45", "--maturity", "0", "--warmup",
                                  "1", "--iterations", "2"});

    ASSERT_EQ(run.exit_code, EXIT_SUCCESS) << run.output;

    EXPECT_TRUE(run.output.starts_with("{\"backend\":\"pthreads\""));
    EXPECT_TRUE(run.output.contains("\"price\":5,"));
    EXPECT_TRUE(run.output.contains("\"standard_error\":0,"));
    EXPECT_TRUE(run.output.contains("\"iterations\":2,"));
    EXPECT_TRUE(run.output.contains("\"warmup\":1,"));
    EXPECT_TRUE(run.output.contains("\"min_ms\":"));
    EXPECT_TRUE(run.output.contains("\"mean_ms\":"));
    EXPECT_EQ(run.output.back(), '\n');
}

TEST(CommandLineTest, ExecutableTrainsWithRequestedThreads) {
    const auto run = RunPthreads(
        {"--threads", "2", "--training-paths", "1007", "--pricing-paths", "2003", "--steps", "8"});
    ASSERT_EQ(run.exit_code, EXIT_SUCCESS) << run.output;
    EXPECT_TRUE(run.output.starts_with("{\"backend\":\"pthreads\""));
    EXPECT_TRUE(run.output.contains("\"threads\":2,"));
    EXPECT_TRUE(run.output.contains("\"price\":"));
    const auto invalid = RunPthreads({"--threads", "0"});
    EXPECT_EQ(invalid.exit_code, EXIT_FAILURE);
    EXPECT_TRUE(invalid.output.contains("threads"));
}

}  // namespace
}  // namespace lsm::pthreads
