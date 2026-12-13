#include "implementations/fpga/step_runner.h"

#include <algorithm>
#include <atomic>
#include <bit>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "implementations/fpga/hls/train_step_kernel.h"
#include "implementations/fpga/hls/types.h"

#ifdef __linux__
#include <fcntl.h>
#include <linux/ioctl.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <unistd.h>
#endif

namespace lsm::fpga {
namespace {

using Clock = std::chrono::steady_clock;

double ElapsedMs(Clock::time_point start, Clock::time_point end) {
    return std::chrono::duration<double, std::milli>(end - start).count();
}

#ifdef __linux__
// TrainStepKernel AXI4-Lite register map (Vitis HLS layout: 64-bit arguments
// take two words plus one reserved word). Matches xtrainstepkernel_hw.h.
constexpr std::uint32_t kCtrlApCtrl = 0x00;
constexpr std::uint32_t kCtrlPrices = 0x10;
constexpr std::uint32_t kCtrlCashIn = 0x1c;
constexpr std::uint32_t kCtrlCashOut = 0x28;
constexpr std::uint32_t kCtrlModelOut = 0x34;
constexpr std::uint32_t kCtrlDiscount = 0x40;
constexpr std::uint32_t kCtrlStrike = 0x4c;
constexpr std::uint32_t kCtrlIsPut = 0x58;
constexpr std::uint32_t kCtrlPathCount = 0x60;

constexpr std::uint32_t kApStart = 0x1u;
constexpr std::uint32_t kApDone = 0x2u;
constexpr std::uint32_t kApIdle = 0x4u;
constexpr std::uint64_t kLowDdrLimit = 0x80000000ULL;

inline void DmaWriteBarrier() {
#if defined(__aarch64__)
    asm volatile("dsb oshst" ::: "memory");
#else
    std::atomic_thread_fence(std::memory_order_seq_cst);
#endif
}

inline void DmaReadBarrier() {
#if defined(__aarch64__)
    asm volatile("dsb oshld" ::: "memory");
#else
    std::atomic_thread_fence(std::memory_order_seq_cst);
#endif
}

struct LsmCmaAllocInfo {
    std::uint64_t size;
    std::uint64_t phys_addr;
};

#define LSM_CMA_MAGIC 'L'
#define LSM_CMA_ALLOC _IOWR(LSM_CMA_MAGIC, 1, LsmCmaAllocInfo)

struct CmaBuffer {
    int fd = -1;
    std::size_t size = 0;
    std::uint64_t phys_addr = 0;
    void* virt = nullptr;

    CmaBuffer() = default;
    CmaBuffer(const CmaBuffer&) = delete;
    CmaBuffer& operator=(const CmaBuffer&) = delete;

    CmaBuffer(CmaBuffer&& other) noexcept
        : fd(std::exchange(other.fd, -1)),
          size(std::exchange(other.size, 0)),
          phys_addr(std::exchange(other.phys_addr, 0)),
          virt(std::exchange(other.virt, nullptr)) {}

    CmaBuffer& operator=(CmaBuffer&& other) noexcept {
        if (this != &other) {
            Release();
            fd = std::exchange(other.fd, -1);
            size = std::exchange(other.size, 0);
            phys_addr = std::exchange(other.phys_addr, 0);
            virt = std::exchange(other.virt, nullptr);
        }
        return *this;
    }

    ~CmaBuffer() {
        Release();
    }

    void Release() {
        if (virt != nullptr && virt != MAP_FAILED) {
            munmap(virt, size);
        }
        if (fd >= 0) {
            close(fd);
        }
        virt = nullptr;
        fd = -1;
    }

    Real* reals() const {
        return static_cast<Real*>(virt);
    }
};

std::expected<CmaBuffer, std::string> AllocateCmaBuffer(std::size_t bytes) {
    CmaBuffer buf;
    buf.fd = open("/dev/lsm_cma", O_RDWR);

    if (buf.fd < 0) {
        return std::unexpected("failed to open /dev/lsm_cma (" + std::string(std::strerror(errno)) +
                               "); load lsm_cma.ko via build_host.sh");
    }

    LsmCmaAllocInfo info{.size = bytes, .phys_addr = 0};

    if (ioctl(buf.fd, LSM_CMA_ALLOC, &info) < 0) {
        return std::unexpected("LSM_CMA_ALLOC ioctl failed: " + std::string(std::strerror(errno)));
    }

    void* mapped = mmap(nullptr, info.size, PROT_READ | PROT_WRITE, MAP_SHARED, buf.fd, 0);

    if (mapped == MAP_FAILED) {
        return std::unexpected("mmap /dev/lsm_cma failed: " + std::string(std::strerror(errno)));
    }

    buf.size = info.size;
    buf.phys_addr = info.phys_addr;
    buf.virt = mapped;

    if (buf.phys_addr >= kLowDdrLimit || buf.size > kLowDdrLimit - buf.phys_addr) {
        return std::unexpected("CMA buffer lies outside the KR260 2 GiB low-DDR PL window");
    }

    return buf;
}

struct MmioMap {
    int fd = -1;
    std::size_t size = 0x10000;
    volatile std::uint32_t* regs = nullptr;

    MmioMap() = default;
    MmioMap(const MmioMap&) = delete;
    MmioMap& operator=(const MmioMap&) = delete;

    MmioMap(MmioMap&& other) noexcept
        : fd(std::exchange(other.fd, -1)), size(other.size), regs(std::exchange(other.regs, {})) {}

    MmioMap& operator=(MmioMap&& other) noexcept {
        if (this != &other) {
            Release();
            fd = std::exchange(other.fd, -1);
            size = other.size;
            regs = std::exchange(other.regs, nullptr);
        }
        return *this;
    }

    ~MmioMap() {
        Release();
    }

    void Release() {
        if (regs != nullptr) {
            munmap(const_cast<std::uint32_t*>(regs), size);
        }
        if (fd >= 0) {
            close(fd);
        }
        regs = nullptr;
        fd = -1;
    }
};

std::expected<MmioMap, std::string> OpenMmio(std::uint64_t base_addr) {
    MmioMap map;
    map.fd = open("/dev/mem", O_RDWR | O_SYNC);

    if (map.fd < 0) {
        return std::unexpected("failed to open /dev/mem (" + std::string(std::strerror(errno)) +
                               "); run with sudo for --mmio");
    }

    void* mapped = mmap(nullptr, map.size, PROT_READ | PROT_WRITE, MAP_SHARED, map.fd,
                        static_cast<off_t>(base_addr));

    if (mapped == MAP_FAILED) {
        return std::unexpected("mmap /dev/mem failed: " + std::string(std::strerror(errno)));
    }

    map.regs = static_cast<volatile std::uint32_t*>(mapped);
    return map;
}

inline void WriteReg(volatile std::uint32_t* base, std::uint32_t byte_offset, std::uint32_t val) {
    base[byte_offset / 4] = val;
}

inline void WriteReg64(volatile std::uint32_t* base, std::uint32_t byte_offset, std::uint64_t val) {
    WriteReg(base, byte_offset, static_cast<std::uint32_t>(val & 0xffffffffULL));
    WriteReg(base, byte_offset + 4, static_cast<std::uint32_t>(val >> 32));
}

inline std::uint32_t ReadReg(volatile std::uint32_t* base, std::uint32_t byte_offset) {
    return base[byte_offset / 4];
}
#endif

void CopyColumn(std::span<const double> src, Real* dst) {
    for (std::size_t i = 0; i < src.size(); ++i) {
        dst[i] = static_cast<Real>(src[i]);
    }
}

}  // namespace

struct TrainStepRunner::Impl {
    bool use_mmio = false;
    std::size_t path_count = 0;
    StepParameters params;

    // Index of the cash-flow buffer holding the current cash flows.
    int cash_index = 0;

    // --emulate: host memory. The kernel reads price columns in place.
    std::vector<Real> cash_cpu[2];
    std::vector<Real> prices_cpu;

#ifdef __linux__
    // --mmio: CMA buffers the PL reads and writes.
    MmioMap mmio;
    CmaBuffer cash_cma[2];
    CmaBuffer prices_cma[2];
    CmaBuffer out_cma;
    int price_index = 0;
    // Column already copied into prices_cma[price_index], if any.
    const double* staged_prices = nullptr;
#endif

    Real* cash(int index) {
#ifdef __linux__
        if (use_mmio) {
            return cash_cma[index].reals();
        }
#endif
        return cash_cpu[index].data();
    }
};

TrainStepRunner::TrainStepRunner(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}

TrainStepRunner::TrainStepRunner(TrainStepRunner&&) noexcept = default;
TrainStepRunner& TrainStepRunner::operator=(TrainStepRunner&&) noexcept = default;
TrainStepRunner::~TrainStepRunner() = default;

std::expected<TrainStepRunner, std::string> TrainStepRunner::Create(const HostConfig& config,
                                                                    std::size_t path_count,
                                                                    const StepParameters& params) {
    if (path_count == 0 || path_count > std::numeric_limits<std::uint32_t>::max()) {
        return std::unexpected("path count must be in [1, UINT32_MAX]");
    }

    if (config.emulate_on_cpu == config.use_mmio) {
        return std::unexpected("pass exactly one of --mmio or --emulate");
    }

    auto impl = std::make_unique<Impl>();
    impl->use_mmio = config.use_mmio;
    impl->path_count = path_count;
    impl->params = params;

    if (config.emulate_on_cpu) {
        impl->cash_cpu[0].resize(path_count);
        impl->cash_cpu[1].resize(path_count);
        if constexpr (!std::is_same_v<Real, double>) {
            impl->prices_cpu.resize(path_count);
        }
        return TrainStepRunner(std::move(impl));
    }

#ifdef __linux__
    auto mmio = OpenMmio(config.mmio_base_addr);

    if (!mmio) {
        return std::unexpected(mmio.error());
    }

    const std::size_t column_bytes = path_count * sizeof(Real);

    for (int i = 0; i < 2; ++i) {
        auto cash = AllocateCmaBuffer(column_bytes);

        if (!cash) {
            return std::unexpected(cash.error());
        }

        auto prices = AllocateCmaBuffer(column_bytes);

        if (!prices) {
            return std::unexpected(prices.error());
        }

        impl->cash_cma[i] = std::move(*cash);
        impl->prices_cma[i] = std::move(*prices);
    }

    auto out = AllocateCmaBuffer(4096);

    if (!out) {
        return std::unexpected(out.error());
    }

    impl->out_cma = std::move(*out);

    // Reading AP_CTRL clears a stale clear-on-read ap_done from an interrupted
    // run; then check that the kernel responds and is idle.
    const auto idle_deadline = Clock::now() + std::chrono::seconds(1);
    std::uint32_t status = ReadReg(mmio->regs, kCtrlApCtrl);
    while ((status & kApIdle) == 0u && status != 0xffffffffu && Clock::now() < idle_deadline) {
        status = ReadReg(mmio->regs, kCtrlApCtrl);
    }
    if (status == 0xffffffffu) {
        return std::unexpected("MMIO AP_CTRL read 0xFFFFFFFF (is the lsm-fpga overlay loaded?)");
    }
    if ((status & kApIdle) == 0u) {
        return std::unexpected("FPGA kernel is not idle on initialization");
    }

    impl->mmio = std::move(*mmio);
    volatile std::uint32_t* regs = impl->mmio.regs;
    WriteReg64(regs, kCtrlModelOut, impl->out_cma.phys_addr);
    WriteReg64(regs, kCtrlDiscount, std::bit_cast<std::uint64_t>(params.discount));
    WriteReg64(regs, kCtrlStrike, std::bit_cast<std::uint64_t>(params.strike));
    WriteReg(regs, kCtrlIsPut, params.is_put ? 1u : 0u);
    WriteReg(regs, kCtrlPathCount, static_cast<std::uint32_t>(path_count));
    return TrainStepRunner(std::move(impl));
#else
    return std::unexpected("--mmio is only supported on Linux (KR260)");
#endif
}

std::span<Real> TrainStepRunner::cash_flows() {
    return {impl_->cash(impl_->cash_index), impl_->path_count};
}

std::expected<QuadraticModelData, std::string> TrainStepRunner::Step(
    std::span<const double> prices, std::span<const double> next_prices) {
    Impl& impl = *impl_;

    if (prices.size() != impl.path_count ||
        (!next_prices.empty() && next_prices.size() != impl.path_count)) {
        return std::unexpected("price column size does not match the path count");
    }

    const int in = impl.cash_index;
    const int out = 1 - in;
    const auto count = static_cast<std::uint32_t>(impl.path_count);
    QuadraticModelData model = {};

    if (!impl.use_mmio) {
        const Real* kernel_prices = nullptr;

        if constexpr (std::is_same_v<Real, double>) {
            kernel_prices = prices.data();
        } else {
            const auto t0 = Clock::now();
            CopyColumn(prices, impl.prices_cpu.data());
            timings_.copy_ms += ElapsedMs(t0, Clock::now());
            kernel_prices = impl.prices_cpu.data();
        }

        const auto t0 = Clock::now();
        TrainStepKernel(kernel_prices, impl.cash(in), impl.cash(out), &model, impl.params.discount,
                        impl.params.strike, impl.params.is_put ? 1u : 0u, count);
        timings_.kernel_ms += ElapsedMs(t0, Clock::now());
    } else {
#ifdef __linux__
        volatile std::uint32_t* regs = impl.mmio.regs;

        // The first step (or a caller that skipped next_prices) copies here.
        if (impl.staged_prices != prices.data()) {
            const auto t0 = Clock::now();
            CopyColumn(prices, impl.prices_cma[impl.price_index].reals());
            timings_.copy_ms += ElapsedMs(t0, Clock::now());
        }

        DmaWriteBarrier();
        WriteReg64(regs, kCtrlPrices, impl.prices_cma[impl.price_index].phys_addr);
        WriteReg64(regs, kCtrlCashIn, impl.cash_cma[in].phys_addr);
        WriteReg64(regs, kCtrlCashOut, impl.cash_cma[out].phys_addr);
        const auto t_start = Clock::now();
        WriteReg(regs, kCtrlApCtrl, kApStart);

        // Copy the next column into the other price buffer while the PL runs.
        const int next_index = 1 - impl.price_index;
        impl.staged_prices = nullptr;

        if (!next_prices.empty()) {
            const auto t0 = Clock::now();
            CopyColumn(next_prices, impl.prices_cma[next_index].reals());
            timings_.copy_ms += ElapsedMs(t0, Clock::now());
            impl.staged_prices = next_prices.data();
        }

        const auto deadline = Clock::now() + std::chrono::seconds(10);
        std::uint32_t polls = 0;
        while ((ReadReg(regs, kCtrlApCtrl) & kApDone) == 0u) {
            if ((++polls & 0x3ffu) == 0u && Clock::now() >= deadline) {
                return std::unexpected("FPGA kernel timed out waiting for ap_done");
            }
        }

        const auto t_done = Clock::now();
        timings_.kernel_ms += ElapsedMs(t_start, t_done);

        DmaReadBarrier();
        model = static_cast<const QuadraticModelData*>(impl.out_cma.virt)[0];
        timings_.sync_from_device_ms += ElapsedMs(t_done, Clock::now());
        impl.price_index = next_index;
#endif
    }

    impl.cash_index = out;

    if ((model.status & kStatusCashFlowOverflow) != 0) {
        return std::unexpected("discounted training cash flow overflowed");
    }

    if ((model.status & kStatusContinuationOverflow) != 0) {
        return std::unexpected("fitted continuation value overflowed");
    }

    if (model.valid != 0 &&
        (!std::isfinite(model.c0) || !std::isfinite(model.c1) || !std::isfinite(model.c2))) {
        return std::unexpected("FPGA regression returned nonfinite coefficients");
    }

    return model;
}

}  // namespace lsm::fpga
