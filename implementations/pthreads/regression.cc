#include "implementations/pthreads/regression.h"

#include <pthread.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numeric>
#include <thread>
#include <vector>

namespace lsm::pthreads::internal {
namespace {

// QR phases are short. Briefly spin before sleeping so a phase handoff
// normally avoids a kernel wakeup, while long delays still let workers sleep.
template <class Value>
Value WaitForChange(std::atomic<Value>& flag, Value previous) {
    for (int attempt = 0; attempt < 4096; ++attempt) {
        const Value current = flag.load(std::memory_order_acquire);

        if (current != previous) {
            return current;
        }

#if defined(__i386__) || defined(__x86_64__)
        __builtin_ia32_pause();
#else
        std::this_thread::yield();
#endif
    }

    flag.wait(previous, std::memory_order_acquire);
    return flag.load(std::memory_order_acquire);
}

// Dispatch each QR phase to the same workers. Release/acquire publication
// makes a phase's writes visible before the next phase starts. Atomic waits
// avoid serializing every worker through a shared mutex on each handoff.
class ParallelRanges {
public:
    ParallelRanges(std::size_t count, std::size_t thread_count)
        : count_(count), workers_(thread_count - 1), arguments_(thread_count - 1) {}

    ParallelRanges(const ParallelRanges&) = delete;
    ParallelRanges& operator=(const ParallelRanges&) = delete;

    ~ParallelRanges() {
        stopping_ = true;
        generation_.fetch_add(1, std::memory_order_release);
        generation_.notify_all();

        for (std::size_t i = 0; i < started_; ++i) {
            pthread_join(workers_[i], nullptr);
        }
    }

    std::expected<void, std::string> Start() {
        for (std::size_t i = 0; i < workers_.size(); ++i) {
            arguments_[i] = {this, i + 1};
            const int error = pthread_create(&workers_[i], nullptr, WorkerMain, &arguments_[i]);

            if (error != 0) {
                return std::unexpected(std::string("could not create regression worker: ") +
                                       std::strerror(error));
            }

            ++started_;
        }

        return {};
    }

    template <class Function>
    void Run(Function function) {
        if (workers_.empty()) {
            function(0, 0, count_);
            return;
        }

        context_ = &function;
        task_ = [](void* context, std::size_t worker, std::size_t begin, std::size_t end) {
            (*static_cast<Function*>(context))(worker, begin, end);
        };
        remaining_.store(started_, std::memory_order_relaxed);
        generation_.fetch_add(1, std::memory_order_release);
        generation_.notify_all();

        function(0, 0, Begin(1));

        // The last worker publishes completion after acquiring all preceding
        // workers' results through the remaining_ read-modify-write sequence.
        auto remaining = remaining_.load(std::memory_order_acquire);

        while (remaining != 0) {
            remaining = WaitForChange(remaining_, remaining);
        }
    }

private:
    struct WorkerArguments {
        ParallelRanges* ranges;
        std::size_t worker;
    };

    static void* WorkerMain(void* context) {
        const auto& argument = *static_cast<WorkerArguments*>(context);
        auto& ranges = *argument.ranges;
        std::uint32_t generation = 0;

        for (;;) {
            generation = WaitForChange(ranges.generation_, generation);

            if (ranges.stopping_) {
                return nullptr;
            }

            const auto task = ranges.task_;
            void* task_context = ranges.context_;
            task(task_context, argument.worker, ranges.Begin(argument.worker),
                 ranges.Begin(argument.worker + 1));

            if (ranges.remaining_.fetch_sub(1, std::memory_order_acq_rel) == 1) {
                ranges.remaining_.notify_one();
            }
        }
    }

    std::size_t Begin(std::size_t worker) const {
        const std::size_t thread_count = workers_.size() + 1;
        return worker * (count_ / thread_count) + std::min(worker, count_ % thread_count);
    }

    const std::size_t count_;
    std::vector<pthread_t> workers_;
    std::vector<WorkerArguments> arguments_;
    std::size_t started_ = 0;
    bool stopping_ = false;
    std::atomic<std::uint32_t> generation_ = 0;
    std::atomic<std::size_t> remaining_ = 0;
    void* context_ = nullptr;
    void (*task_)(void*, std::size_t, std::size_t, std::size_t) = nullptr;
};

struct Partial {
    double minimum = std::numeric_limits<double>::infinity();
    double maximum = -std::numeric_limits<double>::infinity();
    double sum = 0.0;
    bool finite = true;
};

}  // namespace

double QuadraticModel::Predict(double stock_price) const {
    const double z = (stock_price - center) / scale;
    return std::fma(std::fma(coefficients[2], z, coefficients[1]), z, coefficients[0]);
}

std::expected<QuadraticModel, std::string> FitQuadratic(std::span<const double> stock_prices,
                                                        std::span<const double> targets,
                                                        std::size_t thread_count) {
    if (stock_prices.empty() || stock_prices.size() != targets.size()) {
        return std::unexpected("regression needs nonempty, equally sized samples");
    }

    if (thread_count == 0) {
        return std::unexpected("regression thread count must be positive");
    }

    const std::size_t count = stock_prices.size();
    thread_count = std::min(thread_count, count);
    ParallelRanges ranges(count, thread_count);
    std::vector<Partial> partials(thread_count);
    const auto started = ranges.Start();

    if (!started) {
        return std::unexpected(started.error());
    }

    ranges.Run([&](std::size_t worker, std::size_t begin, std::size_t end) {
        Partial partial;

        for (std::size_t i = begin; i < end; ++i) {
            partial.finite =
                partial.finite && std::isfinite(stock_prices[i]) && std::isfinite(targets[i]);
            partial.minimum = std::min(partial.minimum, stock_prices[i]);
            partial.maximum = std::max(partial.maximum, stock_prices[i]);
        }

        partials[worker] = partial;
    });

    double minimum = partials[0].minimum;
    double maximum = partials[0].maximum;

    for (const auto& partial : partials) {
        if (!partial.finite) {
            return std::unexpected("regression samples must be finite");
        }

        minimum = std::min(minimum, partial.minimum);
        maximum = std::max(maximum, partial.maximum);
    }

    QuadraticModel model;
    model.center = std::midpoint(minimum, maximum);
    model.scale = std::max(maximum - model.center, model.center - minimum);

    if (model.scale == 0.0) {
        model.scale = 1.0;
    }

    const auto dot = [&](std::span<const double> left, std::span<const double> right) {
        ranges.Run([&](std::size_t worker, std::size_t begin, std::size_t end) {
            double sum = 0.0;

            for (std::size_t i = begin; i < end; ++i) {
                sum += left[i] * right[i];
            }

            partials[worker].sum = sum;
        });

        double sum = 0.0;

        // Fixed worker order makes a fit repeatable for a fixed thread count.
        for (const auto& partial : partials) {
            sum += partial.sum;
        }

        return sum;
    };

    std::array<std::vector<double>, 3> q;
    std::array<std::array<double, 3>, 3> r = {};
    std::array<double, 3> rhs = {};
    const double threshold =
        64.0 * std::numeric_limits<double>::epsilon() * std::sqrt(static_cast<double>(count));
    const int column_count = static_cast<int>(std::min<std::size_t>(3, count));

    for (int column = 0; column < column_count; ++column) {
        auto& values = q[column];
        values.resize(count);
        ranges.Run([&](std::size_t, std::size_t begin, std::size_t end) {
            for (std::size_t i = begin; i < end; ++i) {
                const double z = (stock_prices[i] - model.center) / model.scale;
                values[i] = column == 0 ? 1.0 : (column == 1 ? z : z * z);
            }
        });

        // Preserve the serial backend's two-pass modified Gram-Schmidt QR.
        for (int pass = 0; pass < 2; ++pass) {
            for (int previous = 0; previous < column; ++previous) {
                const double projection = dot(q[previous], values);
                r[previous][column] += projection;
                ranges.Run([&](std::size_t, std::size_t begin, std::size_t end) {
                    for (std::size_t i = begin; i < end; ++i) {
                        values[i] -= projection * q[previous][i];
                    }
                });
            }
        }

        const double norm = std::sqrt(dot(values, values));

        if (norm <= threshold) {
            break;
        }

        r[column][column] = norm;
        ranges.Run([&](std::size_t, std::size_t begin, std::size_t end) {
            for (std::size_t i = begin; i < end; ++i) {
                values[i] /= norm;
            }
        });
        rhs[column] = dot(values, targets);
        model.degree = column;
    }

    // Only three coefficients: keep this dependent back-substitution serial.
    for (int row = model.degree; row >= 0; --row) {
        double value = rhs[row];

        for (int column = row + 1; column <= model.degree; ++column) {
            value -= r[row][column] * model.coefficients[column];
        }

        model.coefficients[row] = value / r[row][row];
    }

    const auto finite = [](double value) { return std::isfinite(value); };

    if (!std::ranges::all_of(model.coefficients, finite)) {
        return std::unexpected("regression coefficients overflowed");
    }

    return model;
}

}  // namespace lsm::pthreads::internal
