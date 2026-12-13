#include "implementations/fpga/xrt_regression.h"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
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
constexpr std::uint32_t kCtrlApCtrl = 0x00;
constexpr std::uint32_t kCtrlStockPricesLo = 0x10;
constexpr std::uint32_t kCtrlStockPricesHi = 0x14;
constexpr std::uint32_t kCtrlTargetsLo = 0x1c;
constexpr std::uint32_t kCtrlTargetsHi = 0x20;
constexpr std::uint32_t kCtrlModelOutLo = 0x28;
constexpr std::uint32_t kCtrlModelOutHi = 0x2c;
constexpr std::uint32_t kCtrlSampleCount = 0x34;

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
        : fd(other.fd), size(other.size), phys_addr(other.phys_addr), virt(other.virt) {
        other.fd = -1;
        other.size = 0;
        other.phys_addr = 0;
        other.virt = nullptr;
    }

    CmaBuffer& operator=(CmaBuffer&& other) noexcept {
        if (this != &other) {
            if (virt != nullptr && virt != MAP_FAILED) {
                munmap(virt, size);
            }
            if (fd >= 0) {
                close(fd);
            }
            fd = other.fd;
            size = other.size;
            phys_addr = other.phys_addr;
            virt = other.virt;
            other.fd = -1;
            other.size = 0;
            other.phys_addr = 0;
            other.virt = nullptr;
        }
        return *this;
    }

    ~CmaBuffer() {
        if (virt != nullptr && virt != MAP_FAILED) {
            munmap(virt, size);
        }
        if (fd >= 0) {
            close(fd);
        }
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
    return buf;
}

struct MmioMap {
    int fd = -1;
    std::size_t size = 0x10000;
    volatile std::uint32_t* regs = nullptr;

    MmioMap() = default;
    MmioMap(const MmioMap&) = delete;
    MmioMap& operator=(const MmioMap&) = delete;

    MmioMap(MmioMap&& other) noexcept : fd(other.fd), size(other.size), regs(other.regs) {
        other.fd = -1;
        other.regs = nullptr;
    }

    MmioMap& operator=(MmioMap&& other) noexcept {
        if (this != &other) {
            if (regs != nullptr) {
                munmap(const_cast<std::uint32_t*>(regs), size);
            }
            if (fd >= 0) {
                close(fd);
            }
            fd = other.fd;
            size = other.size;
            regs = other.regs;
            other.fd = -1;
            other.regs = nullptr;
        }
        return *this;
    }

    ~MmioMap() {
        if (regs != nullptr) {
            munmap(const_cast<std::uint32_t*>(regs), size);
        }
        if (fd >= 0) {
            close(fd);
        }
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

inline std::uint32_t ReadReg(volatile std::uint32_t* base, std::uint32_t byte_offset) {
    return base[byte_offset / 4];
}
#endif

}  // namespace

struct FpgaQuadraticFitter::Impl {
    bool emulate_on_cpu = false;
    bool use_mmio = false;
    std::size_t max_samples = 0;

    // CPU emulation scratch buffers.
    std::vector<Real> x_cpu;
    std::vector<Real> y_cpu;

#ifdef __linux__
    MmioMap mmio;
    CmaBuffer x_cma;
    CmaBuffer y_cma;
    CmaBuffer out_cma;
#endif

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
    impl->use_mmio = config.use_mmio;
    impl->max_samples = max_samples;

    if (config.emulate_on_cpu) {
        impl->x_cpu.resize(max_samples);
        impl->y_cpu.resize(max_samples);
        return FpgaQuadraticFitter(std::move(impl));
    }

    if (config.use_mmio) {
#ifdef __linux__
        auto mmio = OpenMmio(config.mmio_base_addr);

        if (!mmio) {
            return std::unexpected(mmio.error());
        }

        const std::size_t vec_bytes = max_samples * sizeof(Real);
        auto x_cma = AllocateCmaBuffer(vec_bytes);

        if (!x_cma) {
            return std::unexpected(x_cma.error());
        }

        auto y_cma = AllocateCmaBuffer(vec_bytes);

        if (!y_cma) {
            return std::unexpected(y_cma.error());
        }

        auto out_cma = AllocateCmaBuffer(4096);

        if (!out_cma) {
            return std::unexpected(out_cma.error());
        }

        const auto in_low_ddr = [](const CmaBuffer& buf) {
            return buf.phys_addr < kLowDdrLimit && buf.size <= kLowDdrLimit - buf.phys_addr;
        };
        if (!in_low_ddr(*x_cma) || !in_low_ddr(*y_cma) || !in_low_ddr(*out_cma)) {
            return std::unexpected(
                "CMA buffer physical address lies outside KR260 2 GiB low-DDR PL window");
        }

        // Read AP_CTRL to clear any stale COR ap_done latch from an interrupted run
        // and verify the kernel is idle and responding on the AXI-Lite bus.
        const auto idle_deadline = Clock::now() + std::chrono::seconds(1);
        std::uint32_t status = ReadReg(mmio->regs, kCtrlApCtrl);
        while ((status & kApIdle) == 0u && status != 0xffffffffu && Clock::now() < idle_deadline) {
            status = ReadReg(mmio->regs, kCtrlApCtrl);
        }
        if (status == 0xffffffffu) {
            return std::unexpected(
                "MMIO AP_CTRL read 0xFFFFFFFF (is the lsm-fpga overlay loaded?)");
        }
        if ((status & kApIdle) == 0u) {
            return std::unexpected("FPGA kernel is not idle on initialization");
        }

        impl->mmio = std::move(*mmio);
        impl->x_cma = std::move(*x_cma);
        impl->y_cma = std::move(*y_cma);
        impl->out_cma = std::move(*out_cma);

        WriteReg(impl->mmio.regs, kCtrlStockPricesLo,
                 static_cast<std::uint32_t>(impl->x_cma.phys_addr & 0xffffffffULL));
        WriteReg(impl->mmio.regs, kCtrlStockPricesHi,
                 static_cast<std::uint32_t>(impl->x_cma.phys_addr >> 32));
        WriteReg(impl->mmio.regs, kCtrlTargetsLo,
                 static_cast<std::uint32_t>(impl->y_cma.phys_addr & 0xffffffffULL));
        WriteReg(impl->mmio.regs, kCtrlTargetsHi,
                 static_cast<std::uint32_t>(impl->y_cma.phys_addr >> 32));
        WriteReg(impl->mmio.regs, kCtrlModelOutLo,
                 static_cast<std::uint32_t>(impl->out_cma.phys_addr & 0xffffffffULL));
        WriteReg(impl->mmio.regs, kCtrlModelOutHi,
                 static_cast<std::uint32_t>(impl->out_cma.phys_addr >> 32));

        return FpgaQuadraticFitter(std::move(impl));
#else
        return std::unexpected("--mmio is only supported on Linux (KR260)");
#endif
    }

#ifdef LSM_FPGA_ENABLE_XRT
    if (config.xclbin_path.empty()) {
        return std::unexpected(
            "XRT execution requires --xclbin <path> (or pass --mmio / --emulate)");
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
        "binary was built without XRT support; pass --mmio, --emulate, or recompile with XRT");
#endif
}

std::span<Real> FpgaQuadraticFitter::stock_prices_buffer() {
    Real* data = impl_->x_cpu.data();
#ifdef __linux__
    if (impl_->use_mmio) {
        data = static_cast<Real*>(impl_->x_cma.virt);
    }
#endif
#ifdef LSM_FPGA_ENABLE_XRT
    if (!impl_->emulate_on_cpu && !impl_->use_mmio) {
        data = impl_->x_ptr;
    }
#endif
    return {data, impl_->max_samples};
}

std::span<Real> FpgaQuadraticFitter::targets_buffer() {
    Real* data = impl_->y_cpu.data();
#ifdef __linux__
    if (impl_->use_mmio) {
        data = static_cast<Real*>(impl_->y_cma.virt);
    }
#endif
#ifdef LSM_FPGA_ENABLE_XRT
    if (!impl_->emulate_on_cpu && !impl_->use_mmio) {
        data = impl_->y_ptr;
    }
#endif
    return {data, impl_->max_samples};
}

std::expected<QuadraticModelData, std::string> FpgaQuadraticFitter::Fit(
    std::span<const double> stock_prices, std::span<const double> targets) {
    if (stock_prices.empty() || stock_prices.size() != targets.size()) {
        return std::unexpected("regression needs nonempty, equally sized samples");
    }

    if (stock_prices.size() > impl_->max_samples) {
        return std::unexpected("sample count exceeds pre-allocated FPGA buffer capacity");
    }

    const auto t0 = Clock::now();
    const auto x_dst = stock_prices_buffer();
    const auto y_dst = targets_buffer();

    for (std::size_t i = 0; i < stock_prices.size(); ++i) {
        x_dst[i] = static_cast<Real>(stock_prices[i]);
        y_dst[i] = static_cast<Real>(targets[i]);
    }

    timings_.sync_to_device_ms += ElapsedMs(t0, Clock::now());
    return FitBuffered(stock_prices.size());
}

std::expected<QuadraticModelData, std::string> FpgaQuadraticFitter::FitBuffered(std::size_t count) {
    if (count == 0 || count > impl_->max_samples) {
        return std::unexpected("sample count must be in [1, pre-allocated buffer capacity]");
    }

    const std::uint32_t count_u32 = static_cast<std::uint32_t>(count);
    QuadraticModelData model = {};

    if (impl_->emulate_on_cpu) {
        const auto t0 = Clock::now();
        FitQuadraticKernel(impl_->x_cpu.data(), impl_->y_cpu.data(), &model, count_u32);
        const auto t1 = Clock::now();
        timings_.kernel_ms += ElapsedMs(t0, t1);
    } else if (impl_->use_mmio) {
#ifdef __linux__
        const auto t0 = Clock::now();
        DmaWriteBarrier();
        const auto t1 = Clock::now();
        timings_.sync_to_device_ms += ElapsedMs(t0, t1);

        WriteReg(impl_->mmio.regs, kCtrlSampleCount, count_u32);
        WriteReg(impl_->mmio.regs, kCtrlApCtrl, kApStart);

        const auto deadline = t1 + std::chrono::seconds(10);
        std::uint32_t polls = 0;
        while ((ReadReg(impl_->mmio.regs, kCtrlApCtrl) & kApDone) == 0u) {
            if ((++polls & 0x3ffu) == 0u && Clock::now() >= deadline) {
                return std::unexpected("FPGA kernel timed out waiting for ap_done");
            }
        }

        const auto t2 = Clock::now();
        timings_.kernel_ms += ElapsedMs(t1, t2);

        DmaReadBarrier();
        const auto* out_src = static_cast<const QuadraticModelData*>(impl_->out_cma.virt);
        model = out_src[0];
        const auto t3 = Clock::now();
        timings_.sync_from_device_ms += ElapsedMs(t2, t3);
#endif
    } else {
#ifdef LSM_FPGA_ENABLE_XRT
        try {
            const auto t0 = Clock::now();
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
