#include "implementations/fpga/hls/train_step_kernel.h"

#include <cstdint>

namespace lsm {
namespace fpga {

static constexpr double kFp64Epsilon = 2.2204460492503131e-16;
static constexpr double kFp64Max = 1.7976931348623157e308;

struct ItmRange {
    double center;
    double scale;
    double inv_scale;
    std::uint32_t count;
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

// Two comparisons instead of <cmath> isfinite: NaN fails both, +-inf fails one.
static inline bool IsFinite(double value) {
#pragma HLS INLINE
    return value >= -kFp64Max && value <= kFp64Max;
}

// Exercise value before the max(., 0) in Payoff (common/option.cc). A path is in
// the money when this is positive, and then it equals Payoff.
static inline double ExerciseValue(double spot, double strike, bool is_put) {
#pragma HLS INLINE
    return is_put ? strike - spot : spot - strike;
}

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
    model.status = 0;
    model.sample_count = 0;
    return model;
}

// Pass 1: number of in-the-money paths and the center/scale of their prices.
static ItmRange FindItmRange(const Real* prices, std::uint32_t path_count, double strike,
                             bool is_put) {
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

    std::uint32_t count = 0;

PASS1_RANGE_LOOP:
    for (std::uint32_t i = 0; i < path_count; ++i) {
#pragma HLS PIPELINE II = 1
#pragma HLS LOOP_TRIPCOUNT min = 1 max = 2000000 avg = 50000
#pragma HLS DEPENDENCE variable = min_part inter distance = 4 true
#pragma HLS DEPENDENCE variable = max_part inter distance = 4 true
#pragma HLS DEPENDENCE variable = has_part inter distance = 4 true
        const std::uint32_t slot = i & (kRangePartitions - 1);
        const double spot = static_cast<double>(prices[i]);
        const bool itm = ExerciseValue(spot, strike, is_put) > 0.0;
        const bool first = !has_part[slot];
        const double cur_min = min_part[slot];
        const double cur_max = max_part[slot];

        if (itm) {
            min_part[slot] = (first || spot < cur_min) ? spot : cur_min;
            max_part[slot] = (first || spot > cur_max) ? spot : cur_max;
            has_part[slot] = true;
        }

        count += itm ? 1u : 0u;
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

    ItmRange range = {};
    range.center = center;
    range.scale = scale;
    range.inv_scale = 1.0 / scale;
    range.count = count;
    return range;
}

// Pass 2: normal equations over in-the-money paths. Out-of-the-money paths add
// zero, which leaves the sums unchanged.
static NormalEquations AccumulateNormalEquations(const Real* prices, const Real* cash_in,
                                                 std::uint32_t path_count, double discount,
                                                 double strike, bool is_put, Accum center,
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

    const Accum zero = static_cast<Accum>(0.0);

PASS2_ACCUM_LOOP:
    for (std::uint32_t i = 0; i < path_count; ++i) {
#pragma HLS PIPELINE II = 1
#pragma HLS LOOP_TRIPCOUNT min = 1 max = 2000000 avg = 50000
#pragma HLS DEPENDENCE variable = p_s1 inter distance = 8 true
#pragma HLS DEPENDENCE variable = p_s2 inter distance = 8 true
#pragma HLS DEPENDENCE variable = p_s3 inter distance = 8 true
#pragma HLS DEPENDENCE variable = p_s4 inter distance = 8 true
#pragma HLS DEPENDENCE variable = p_sy0 inter distance = 8 true
#pragma HLS DEPENDENCE variable = p_sy1 inter distance = 8 true
#pragma HLS DEPENDENCE variable = p_sy2 inter distance = 8 true
        const std::uint32_t slot = i & (kPartialSums - 1);
        const double spot = static_cast<double>(prices[i]);
        const bool itm = ExerciseValue(spot, strike, is_put) > 0.0;
        const Accum y = static_cast<Accum>(static_cast<Real>(cash_in[i] * discount));
        const Accum z = (static_cast<Accum>(spot) - center) * inv_scale;
        const Accum z2 = z * z;
        const Accum z3 = z2 * z;
        const Accum z4 = z2 * z2;

        p_s1[slot] += itm ? z : zero;
        p_s2[slot] += itm ? z2 : zero;
        p_s3[slot] += itm ? z3 : zero;
        p_s4[slot] += itm ? z4 : zero;
        p_sy0[slot] += itm ? y : zero;
        p_sy1[slot] += itm ? z * y : zero;
        p_sy2[slot] += itm ? z2 * y : zero;
    }

    Accum sum_s1 = zero;
    Accum sum_s2 = zero;
    Accum sum_s3 = zero;
    Accum sum_s4 = zero;
    Accum sum_sy0 = zero;
    Accum sum_sy1 = zero;
    Accum sum_sy2 = zero;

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

// 3x3 LDLT of X^T X with the same rank tests as the serial MGS QR fit.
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

// Pass 3: exercise decision and cash-flow update for every path.
static std::uint64_t UpdateCashFlows(const Real* prices, const Real* cash_in, Real* cash_out,
                                     std::uint32_t path_count, double discount, double strike,
                                     bool is_put, bool has_model, double c0, double c1, double c2,
                                     double center, double inv_scale) {
#pragma HLS INLINE off
    bool cash_overflow = false;
    bool continuation_overflow = false;

PASS3_UPDATE_LOOP:
    for (std::uint32_t i = 0; i < path_count; ++i) {
#pragma HLS PIPELINE II = 1
#pragma HLS LOOP_TRIPCOUNT min = 1 max = 2000000 avg = 50000
        const double spot = static_cast<double>(prices[i]);
        const double y = static_cast<double>(static_cast<Real>(cash_in[i] * discount));
        const double exercise = ExerciseValue(spot, strike, is_put);
        const bool candidate = has_model && exercise > 0.0;
        const double z = (spot - center) * inv_scale;
        const double continuation = (c2 * z + c1) * z + c0;
        const double hold_floor = 0.0 < continuation ? continuation : 0.0;
        const bool exercise_now = candidate && exercise >= hold_floor;

        cash_out[i] = static_cast<Real>(exercise_now ? exercise : y);
        cash_overflow |= !IsFinite(y);
        continuation_overflow |= candidate && !IsFinite(continuation);
    }

    return (cash_overflow ? kStatusCashFlowOverflow : 0u) |
           (continuation_overflow ? kStatusContinuationOverflow : 0u);
}

}  // namespace fpga
}  // namespace lsm

extern "C" {

void TrainStepKernel(const lsm::fpga::Real* prices, const lsm::fpga::Real* cash_in,
                     lsm::fpga::Real* cash_out, lsm::fpga::QuadraticModelData* model_out,
                     double discount, double strike, std::uint32_t is_put,
                     std::uint32_t path_count) {
#pragma HLS INTERFACE m_axi port = prices offset = slave bundle = gmem_x depth = \
    lsm::fpga::kCosimPathsDepth max_read_burst_length = 64 num_read_outstanding = 16
#pragma HLS INTERFACE m_axi port = cash_in offset = slave bundle = gmem_y depth = \
    lsm::fpga::kCosimPathsDepth max_read_burst_length = 64 num_read_outstanding = 16
#pragma HLS INTERFACE m_axi port = cash_out offset = slave bundle = gmem_out depth = \
    lsm::fpga::kCosimPathsDepth max_write_burst_length = 64 num_write_outstanding = 16
// The 64-byte model gets its own bundle: sharing gmem_out would widen that port
// to 512 bits and stop the 64-bit cash_out writes from forming bursts.
#pragma HLS INTERFACE m_axi port = model_out offset = slave bundle = gmem_model depth = \
    lsm::fpga::kCosimModelDepth
#pragma HLS INTERFACE s_axilite port = prices bundle = control
#pragma HLS INTERFACE s_axilite port = cash_in bundle = control
#pragma HLS INTERFACE s_axilite port = cash_out bundle = control
#pragma HLS INTERFACE s_axilite port = model_out bundle = control
#pragma HLS INTERFACE s_axilite port = discount bundle = control
#pragma HLS INTERFACE s_axilite port = strike bundle = control
#pragma HLS INTERFACE s_axilite port = is_put bundle = control
#pragma HLS INTERFACE s_axilite port = path_count bundle = control
#pragma HLS INTERFACE s_axilite port = return bundle = control

    using lsm::fpga::Accum;
    using lsm::fpga::AccumulateNormalEquations;
    using lsm::fpga::FindItmRange;
    using lsm::fpga::ItmRange;
    using lsm::fpga::MakeInvalidModel;
    using lsm::fpga::NormalEquations;
    using lsm::fpga::QuadraticModelData;
    using lsm::fpga::SolveLdlt;
    using lsm::fpga::UpdateCashFlows;

    const bool put = is_put != 0u;
    const ItmRange range = FindItmRange(prices, path_count, strike, put);
    QuadraticModelData model = MakeInvalidModel();

    if (range.count > 0) {
        const NormalEquations eq = AccumulateNormalEquations(
            prices, cash_in, path_count, discount, strike, put, static_cast<Accum>(range.center),
            static_cast<Accum>(range.inv_scale));
        model = SolveLdlt(range.count, eq, range.center, range.scale);
    }

    model.status = UpdateCashFlows(prices, cash_in, cash_out, path_count, discount, strike, put,
                                   model.valid != 0, model.c0, model.c1, model.c2, model.center,
                                   range.inv_scale);
    model.sample_count = range.count;
    model_out[0] = model;
}

}  // extern "C"
