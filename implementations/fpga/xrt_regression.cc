#include "implementations/fpga/xrt_regression.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <string>
#include <vector>

#include "implementations/fpga/hls/fit_quadratic_kernel.h"
#include "implementations/fpga/hls/types.h"

#ifdef LSM_FPGA_ENABLE_XRT
#include <exception>

#include "xrt/xrt_bo.h"
#include "xrt/xrt_device.h"
#include "xrt/xrt_kernel.h"
#endif

namespace lsm::fpga {
namespace {

using Clock = std::chrono::steady_clock;

double ElapsedMs(Clock::time_point start, Clock::time_point end) {
    return std::chrono::duration<double, std::milli>(end - start).count();
}

}  // namespace

struct FpgaQuadraticFitter::Impl {
    bool emulate_on_cpu = false;
    std::size_t max_samples = 0;

    // CPU emulation scratch buffers.
    std::vector<Real> x_cpu;
    std::vector<Real> y_cpu;

#ifdef LSM_FPGA_ENABLE_XRT
    xrt::device device;
    xrt::kernel kernel;
    xrt::bo x_bo;
    xrt::bo y_bo;
    xrt::bo out_bo;
    Real* x_ptr = nullptr;
    Real* y_ptr = nullptr;
    QuadraticModelData* out_ptr = nullptr;
#endif
};

FpgaQuadraticFitter::FpgaQuadraticFitter(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}

FpgaQuadraticFitter::FpgaQuadraticFitter(FpgaQuadraticFitter&&) noexcept = default;
FpgaQuadraticFitter& FpgaQuadraticFitter::operator=(FpgaQuadraticFitter&&) noexcept = default;
FpgaQuadraticFitter::~FpgaQuadraticFitter() = default;

std::expected<FpgaQuadraticFitter, std::string> FpgaQuadraticFitter::Create(
    const HostConfig& config, std::size_t max_samples) {
    if (max_samples == 0 || max_samples > std::numeric_limits<std::uint32_t>::max()) {
        return std::unexpected("max_samples must be in [1, UINT32_MAX]");
    }

    auto impl = std::make_unique<Impl>();
    impl->emulate_on_cpu = config.emulate_on_cpu;
    impl->max_samples = max_samples;

    if (config.emulate_on_cpu) {
        impl->x_cpu.resize(max_samples);
        impl->y_cpu.resize(max_samples);
        return FpgaQuadraticFitter(std::move(impl));
    }

#ifdef LSM_FPGA_ENABLE_XRT
    if (config.xclbin_path.empty()) {
        return std::unexpected("XRT execution requires --xclbin <path> (or pass --emulate)");
    }

    try {
        impl->device = xrt::device(config.device_index);
        const xrt::uuid uuid = impl->device.load_xclbin(config.xclbin_path);
        impl->kernel = xrt::kernel(impl->device, uuid, config.kernel_name);

        const std::size_t vec_bytes = max_samples * sizeof(Real);
        impl->x_bo = xrt::bo(impl->device, vec_bytes, impl->kernel.group_id(0));
        impl->y_bo = xrt::bo(impl->device, vec_bytes, impl->kernel.group_id(1));
        impl->out_bo = xrt::bo(impl->device, sizeof(QuadraticModelData), impl->kernel.group_id(2));

        impl->x_ptr = impl->x_bo.map<Real*>();
        impl->y_ptr = impl->y_bo.map<Real*>();
        impl->out_ptr = impl->out_bo.map<QuadraticModelData*>();
        return FpgaQuadraticFitter(std::move(impl));
    } catch (const std::exception& ex) {
        return std::unexpected(std::string("XRT initialization failed: ") + ex.what());
    }
#else
    return std::unexpected(
        "binary was built without XRT support; recompile with -DLSM_FPGA_ENABLE_XRT or pass "
        "--emulate");
#endif
}

std::expected<QuadraticModelData, std::string> FpgaQuadraticFitter::Fit(
    std::span<const double> stock_prices, std::span<const double> targets) {
    if (stock_prices.empty() || stock_prices.size() != targets.size()) {
        return std::unexpected("regression needs nonempty, equally sized samples");
    }

    if (stock_prices.size() > impl_->max_samples) {
        return std::unexpected("sample count exceeds pre-allocated FPGA buffer capacity");
    }

    const std::size_t count = stock_prices.size();
    const std::uint32_t count_u32 = static_cast<std::uint32_t>(count);
    QuadraticModelData model = {};

    if (impl_->emulate_on_cpu) {
        for (std::size_t i = 0; i < count; ++i) {
            impl_->x_cpu[i] = static_cast<Real>(stock_prices[i]);
            impl_->y_cpu[i] = static_cast<Real>(targets[i]);
        }

        const auto t0 = Clock::now();
        FitQuadraticKernel(impl_->x_cpu.data(), impl_->y_cpu.data(), &model, count_u32);
        const auto t1 = Clock::now();
        timings_.kernel_ms += ElapsedMs(t0, t1);
    } else {
#ifdef LSM_FPGA_ENABLE_XRT
        try {
            const auto t0 = Clock::now();

            for (std::size_t i = 0; i < count; ++i) {
                impl_->x_ptr[i] = static_cast<Real>(stock_prices[i]);
                impl_->y_ptr[i] = static_cast<Real>(targets[i]);
            }

            const std::size_t bytes = count * sizeof(Real);
            impl_->x_bo.sync(XCL_BO_SYNC_BO_TO_DEVICE, bytes, 0);
            impl_->y_bo.sync(XCL_BO_SYNC_BO_TO_DEVICE, bytes, 0);
            const auto t1 = Clock::now();
            timings_.sync_to_device_ms += ElapsedMs(t0, t1);

            auto run = impl_->kernel(impl_->x_bo, impl_->y_bo, impl_->out_bo, count_u32);
            run.wait();
            const auto t2 = Clock::now();
            timings_.kernel_ms += ElapsedMs(t1, t2);

            impl_->out_bo.sync(XCL_BO_SYNC_BO_FROM_DEVICE);
            model = impl_->out_ptr[0];
            const auto t3 = Clock::now();
            timings_.sync_from_device_ms += ElapsedMs(t2, t3);
        } catch (const std::exception& ex) {
            return std::unexpected(std::string("XRT FitQuadraticKernel failed: ") + ex.what());
        }
#endif
    }

    if (model.valid == 0 || !std::isfinite(model.c0) || !std::isfinite(model.c1) ||
        !std::isfinite(model.c2)) {
        return std::unexpected("FPGA regression returned invalid or nonfinite coefficients");
    }

    return model;
}

}  // namespace lsm::fpga
