#include "implementations/fpga/hls/fit_quadratic_kernel.h"

#include <cstdint>

namespace lsm {
namespace fpga {

static constexpr double kFp64Epsilon = 2.2204460492503131e-16;

struct SampleRange {
    double center;
    double scale;
    double inv_scale;
};

struct NormalEquations {
    double s1;
    double s2;
    double s3;
    double s4;
    double sy0;
    double sy1;
    double sy2;
};

static inline QuadraticModelData MakeInvalidModel() {
#pragma HLS INLINE
    QuadraticModelData model = {};
    model.c0 = 0.0;
    model.c1 = 0.0;
    model.c2 = 0.0;
    model.center = 0.0;
    model.scale = 1.0;
    model.degree = 0;
    model.valid = 0;
    model.reserved0 = 0;
    model.reserved1 = 0;
    return model;
}

static SampleRange FindRange(const Real* stock_prices, std::uint32_t sample_count) {
#pragma HLS INLINE off
    double min_part[kRangePartitions];
    double max_part[kRangePartitions];
    bool has_part[kRangePartitions];
#pragma HLS ARRAY_PARTITION variable = min_part complete
#pragma HLS ARRAY_PARTITION variable = max_part complete
#pragma HLS ARRAY_PARTITION variable = has_part complete

INIT_RANGE_PART:
    for (std::uint32_t k = 0; k < kRangePartitions; ++k) {
#pragma HLS UNROLL
        min_part[k] = 0.0;
        max_part[k] = 0.0;
        has_part[k] = false;
    }

PASS1_RANGE_LOOP:
    for (std::uint32_t i = 0; i < sample_count; ++i) {
#pragma HLS PIPELINE II = 1
#pragma HLS LOOP_TRIPCOUNT min = 1 max = 1000000 avg = 4096
#pragma HLS DEPENDENCE variable = min_part inter distance = 4 true
#pragma HLS DEPENDENCE variable = max_part inter distance = 4 true
#pragma HLS DEPENDENCE variable = has_part inter distance = 4 true
        const std::uint32_t slot = i & (kRangePartitions - 1);
        const double spot = static_cast<double>(stock_prices[i]);
        const bool first = !has_part[slot];
        const double cur_min = min_part[slot];
        const double cur_max = max_part[slot];
        min_part[slot] = (first || spot < cur_min) ? spot : cur_min;
        max_part[slot] = (first || spot > cur_max) ? spot : cur_max;
        has_part[slot] = true;
    }

    bool has_any = false;
    double global_min = 0.0;
    double global_max = 0.0;

REDUCE_RANGE_PART:
    for (std::uint32_t k = 0; k < kRangePartitions; ++k) {
#pragma HLS PIPELINE off
        if (has_part[k]) {
            if (!has_any || min_part[k] < global_min) {
                global_min = min_part[k];
            }

            if (!has_any || max_part[k] > global_max) {
                global_max = max_part[k];
            }

            has_any = true;
        }
    }

    const double center = global_min + 0.5 * (global_max - global_min);
    const double upper_span = global_max - center;
    const double lower_span = center - global_min;
    const double raw_scale = upper_span > lower_span ? upper_span : lower_span;
    const double scale = raw_scale == 0.0 ? 1.0 : raw_scale;

    SampleRange range = {};
    range.center = center;
    range.scale = scale;
    range.inv_scale = 1.0 / scale;
    return range;
}

static NormalEquations AccumulateNormalEquations(const Real* stock_prices, const Real* targets,
                                                 std::uint32_t sample_count, Accum center,
                                                 Accum inv_scale) {
#pragma HLS INLINE off
    Accum p_s1[kPartialSums];
    Accum p_s2[kPartialSums];
    Accum p_s3[kPartialSums];
    Accum p_s4[kPartialSums];
    Accum p_sy0[kPartialSums];
    Accum p_sy1[kPartialSums];
    Accum p_sy2[kPartialSums];
#pragma HLS ARRAY_PARTITION variable = p_s1 complete
#pragma HLS ARRAY_PARTITION variable = p_s2 complete
#pragma HLS ARRAY_PARTITION variable = p_s3 complete
#pragma HLS ARRAY_PARTITION variable = p_s4 complete
#pragma HLS ARRAY_PARTITION variable = p_sy0 complete
#pragma HLS ARRAY_PARTITION variable = p_sy1 complete
#pragma HLS ARRAY_PARTITION variable = p_sy2 complete

INIT_ACCUM_PART:
    for (std::uint32_t k = 0; k < kPartialSums; ++k) {
#pragma HLS UNROLL
        p_s1[k] = static_cast<Accum>(0.0);
        p_s2[k] = static_cast<Accum>(0.0);
        p_s3[k] = static_cast<Accum>(0.0);
        p_s4[k] = static_cast<Accum>(0.0);
        p_sy0[k] = static_cast<Accum>(0.0);
        p_sy1[k] = static_cast<Accum>(0.0);
        p_sy2[k] = static_cast<Accum>(0.0);
    }

PASS2_ACCUM_LOOP:
    for (std::uint32_t i = 0; i < sample_count; ++i) {
#pragma HLS PIPELINE II = 1
#pragma HLS LOOP_TRIPCOUNT min = 1 max = 1000000 avg = 4096
#pragma HLS DEPENDENCE variable = p_s1 inter distance = 8 true
#pragma HLS DEPENDENCE variable = p_s2 inter distance = 8 true
#pragma HLS DEPENDENCE variable = p_s3 inter distance = 8 true
#pragma HLS DEPENDENCE variable = p_s4 inter distance = 8 true
#pragma HLS DEPENDENCE variable = p_sy0 inter distance = 8 true
#pragma HLS DEPENDENCE variable = p_sy1 inter distance = 8 true
#pragma HLS DEPENDENCE variable = p_sy2 inter distance = 8 true
        const std::uint32_t slot = i & (kPartialSums - 1);
        const Accum y = static_cast<Accum>(targets[i]);
        const Accum z = (static_cast<Accum>(stock_prices[i]) - center) * inv_scale;
        const Accum z2 = z * z;
        const Accum z3 = z2 * z;
        const Accum z4 = z2 * z2;

        p_s1[slot] += z;
        p_s2[slot] += z2;
        p_s3[slot] += z3;
        p_s4[slot] += z4;
        p_sy0[slot] += y;
        p_sy1[slot] += z * y;
        p_sy2[slot] += z2 * y;
    }

    Accum sum_s1 = static_cast<Accum>(0.0);
    Accum sum_s2 = static_cast<Accum>(0.0);
    Accum sum_s3 = static_cast<Accum>(0.0);
    Accum sum_s4 = static_cast<Accum>(0.0);
    Accum sum_sy0 = static_cast<Accum>(0.0);
    Accum sum_sy1 = static_cast<Accum>(0.0);
    Accum sum_sy2 = static_cast<Accum>(0.0);

REDUCE_ACCUM_PART:
    for (std::uint32_t k = 0; k < kPartialSums; ++k) {
#pragma HLS PIPELINE off
        sum_s1 += p_s1[k];
        sum_s2 += p_s2[k];
        sum_s3 += p_s3[k];
        sum_s4 += p_s4[k];
        sum_sy0 += p_sy0[k];
        sum_sy1 += p_sy1[k];
        sum_sy2 += p_sy2[k];
    }

    NormalEquations eq = {};
    eq.s1 = static_cast<double>(sum_s1);
    eq.s2 = static_cast<double>(sum_s2);
    eq.s3 = static_cast<double>(sum_s3);
    eq.s4 = static_cast<double>(sum_s4);
    eq.sy0 = static_cast<double>(sum_sy0);
    eq.sy1 = static_cast<double>(sum_sy1);
    eq.sy2 = static_cast<double>(sum_sy2);
    return eq;
}

static QuadraticModelData SolveLdlt(std::uint32_t sample_count, const NormalEquations& eq,
                                    double center, double scale) {
#pragma HLS INLINE off
    QuadraticModelData model = MakeInvalidModel();
    model.center = center;
    model.scale = scale;
    model.valid = 1;

    const double n = static_cast<double>(sample_count);
    const double d0 = n;
    const double b0 = eq.sy0;
    const double pivot_tol = 64.0 * kFp64Epsilon * n;

    double c0 = b0 / d0;
    double c1 = 0.0;
    double c2 = 0.0;
    std::int32_t degree = 0;

    if (sample_count >= 2) {
        const double l10 = eq.s1 / d0;
        const double d1 = eq.s2 - l10 * l10 * d0;

        if (d1 > pivot_tol) {
            const double y0 = b0;
            const double y1 = eq.sy1 - l10 * y0;

            degree = 1;
            c1 = y1 / d1;
            c0 = (y0 / d0) - l10 * c1;

            if (sample_count >= 3) {
                const double l20 = eq.s2 / d0;
                const double l21 = (eq.s3 - l20 * l10 * d0) / d1;
                const double d2 = eq.s4 - l20 * l20 * d0 - l21 * l21 * d1;

                if (d2 > pivot_tol) {
                    const double y2 = eq.sy2 - l20 * y0 - l21 * y1;

                    degree = 2;
                    c2 = y2 / d2;
                    c1 = (y1 / d1) - l21 * c2;
                    c0 = (y0 / d0) - l10 * c1 - l20 * c2;
                }
            }
        }
    }

    model.c0 = c0;
    model.c1 = c1;
    model.c2 = c2;
    model.degree = degree;
    return model;
}

}  // namespace fpga
}  // namespace lsm

extern "C" {

void FitQuadraticKernel(const lsm::fpga::Real* stock_prices, const lsm::fpga::Real* targets,
                        lsm::fpga::QuadraticModelData* model_out, std::uint32_t sample_count) {
#pragma HLS INTERFACE m_axi port = stock_prices offset = slave bundle = gmem_x depth = \
    lsm::fpga::kCosimSamplesDepth max_read_burst_length = 64 num_read_outstanding = 16
#pragma HLS INTERFACE m_axi port = targets offset = slave bundle = gmem_y depth = \
    lsm::fpga::kCosimSamplesDepth max_read_burst_length = 64 num_read_outstanding = 16
#pragma HLS INTERFACE m_axi port = model_out offset = slave bundle = gmem_out depth = \
    lsm::fpga::kCosimModelDepth
#pragma HLS INTERFACE s_axilite port = stock_prices bundle = control
#pragma HLS INTERFACE s_axilite port = targets bundle = control
#pragma HLS INTERFACE s_axilite port = model_out bundle = control
#pragma HLS INTERFACE s_axilite port = sample_count bundle = control
#pragma HLS INTERFACE s_axilite port = return bundle = control

    using lsm::fpga::Accum;
    using lsm::fpga::AccumulateNormalEquations;
    using lsm::fpga::FindRange;
    using lsm::fpga::MakeInvalidModel;
    using lsm::fpga::NormalEquations;
    using lsm::fpga::SampleRange;
    using lsm::fpga::SolveLdlt;

    if (sample_count == 0) {
        model_out[0] = MakeInvalidModel();
        return;
    }

    const SampleRange range = FindRange(stock_prices, sample_count);
    const NormalEquations eq = AccumulateNormalEquations(stock_prices, targets, sample_count,
                                                         static_cast<Accum>(range.center),
                                                         static_cast<Accum>(range.inv_scale));
    model_out[0] = SolveLdlt(sample_count, eq, range.center, range.scale);
}

}  // extern "C"
