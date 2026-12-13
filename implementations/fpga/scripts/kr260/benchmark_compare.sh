#!/usr/bin/env bash
# Runs lsm_fpga twice on identical parameters: once with TrainStepKernel
# compiled for the Cortex-A53 (--emulate, the CPU baseline) and once on the PL
# (--mmio). Both runs use the same host code, so the comparison isolates the PL.
# Checks numerical agreement, measures peak RSS, runs the isolated step
# benchmark, and saves raw JSON under results/.
#
# Usage:
#   ./benchmark_compare.sh [--preset quick|medium|large] [--repo-dir DIR]

set -euo pipefail

PRESET="quick"
REPO_DIR="${HOME}/longstaff-schwartz"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --preset)
            PRESET="$2"
            shift 2
            ;;
        --repo-dir)
            REPO_DIR="$2"
            shift 2
            ;;
        -h|--help)
            sed -n '2,9p' "$0"
            exit 0
            ;;
        *)
            echo "[ERR] Unknown argument: $1" >&2
            exit 1
            ;;
    esac
done

BIN_DIR="${REPO_DIR}/build-kr260"
FPGA_BIN="${BIN_DIR}/lsm_fpga"
STEP_BENCH_BIN="${BIN_DIR}/lsm_step_bench"

if [[ ! -x "${FPGA_BIN}" ]]; then
    echo "[ERR] ${FPGA_BIN} not found. Run build_host.sh first." >&2
    exit 1
fi

case "${PRESET}" in
    quick)
        TRAIN_PATHS=50000
        PRICE_PATHS=50000
        STEPS=50
        ITERS=2
        WARMUP=1
        BENCH_PATHS=50000
        BENCH_STEPS=49
        ;;
    medium)
        TRAIN_PATHS=250000
        PRICE_PATHS=50000
        STEPS=100
        ITERS=2
        WARMUP=0
        BENCH_PATHS=250000
        BENCH_STEPS=99
        ;;
    large)
        # ~2.4 GiB peak RSS (near the limit of the 4 GB KR260 with 0 B swap).
        TRAIN_PATHS=2000000
        PRICE_PATHS=50000
        STEPS=150
        ITERS=1
        WARMUP=0
        BENCH_PATHS=2000000
        BENCH_STEPS=149
        ;;
    *)
        echo "[ERR] Invalid preset '${PRESET}'. Use quick, medium, or large." >&2
        exit 1
        ;;
esac

COMMON_ARGS=(
    --option put --spot 28 --strike 40 --rate 0.06 --dividend 0
    --volatility 0.3 --maturity 2
    --training-paths "${TRAIN_PATHS}"
    --pricing-paths "${PRICE_PATHS}"
    --steps "${STEPS}"
    --seed 42
    --iterations "${ITERS}"
    --warmup "${WARMUP}"
)

if [[ -e "/dev/lsm_cma" ]] &&
     sudo xmutil listapps 2>/dev/null | awk '$NF=="lsm-fpga" && $(NF-1) != "-1" {found=1} END {exit !found}'; then
    PL_MODE_ARGS=(--mmio)
else
    echo "[ERR] No PL target: lsm-fpga overlay not active or /dev/lsm_cma missing." >&2
    echo "      Run load_overlay.sh (or build_host.sh for lsm_cma)." >&2
    exit 1
fi

RESULTS_DIR="${REPO_DIR}/results"
mkdir -p "${RESULTS_DIR}"
STAMP="$(date +%Y%m%d_%H%M%S)"
TMP_CPU_TIME="$(mktemp -p "${RESULTS_DIR}" .time_cpu.XXXXXX)"
TMP_PL_TIME="$(mktemp -p "${RESULTS_DIR}" .time_pl.XXXXXX)"
trap 'rm -f "${TMP_CPU_TIME}" "${TMP_PL_TIME}"' EXIT

run_measured() {
    local use_sudo="$1"
    local time_out="$2"
    shift 2
    if [[ -x "/usr/bin/time" ]]; then
        if [[ "${use_sudo}" -eq 1 ]]; then
            sudo /usr/bin/time -v -o "${time_out}" "$@"
        else
            /usr/bin/time -v -o "${time_out}" "$@"
        fi
    else
        : > "${time_out}"
        if [[ "${use_sudo}" -eq 1 ]]; then
            sudo "$@"
        else
            "$@"
        fi
    fi
}

echo "[BENCH] Preset: ${PRESET} (train=${TRAIN_PATHS}, price=${PRICE_PATHS}, steps=${STEPS}, iters=${ITERS}, warmup=${WARMUP})"
echo "[BENCH] Running CPU baseline (--emulate)..."
CPU_JSON="$(run_measured 0 "${TMP_CPU_TIME}" "${FPGA_BIN}" --emulate "${COMMON_ARGS[@]}")"

echo "[BENCH] Running PL (${PL_MODE_ARGS[*]})..."
PL_JSON="$(run_measured 1 "${TMP_PL_TIME}" "${FPGA_BIN}" "${PL_MODE_ARGS[@]}" "${COMMON_ARGS[@]}")"

STEP_BENCH_JSON=""
if [[ -x "${STEP_BENCH_BIN}" ]]; then
    echo "[BENCH] Running isolated step benchmark (paths=${BENCH_PATHS}, steps=${BENCH_STEPS})..."
    STEP_BENCH_JSON="$(sudo "${STEP_BENCH_BIN}" --mmio --paths "${BENCH_PATHS}" --steps "${BENCH_STEPS}")"
fi

OUT_FILE="${RESULTS_DIR}/kr260_compare_${PRESET}_${STAMP}.json"

python3 - "${CPU_JSON}" "${PL_JSON}" "${TMP_CPU_TIME}" "${TMP_PL_TIME}" "${OUT_FILE}" "${STEP_BENCH_JSON}" <<'PY'
import json
import re
import sys

cpu = json.loads(sys.argv[1])
pl = json.loads(sys.argv[2])
cpu_time_path, pl_time_path, out_path = sys.argv[3], sys.argv[4], sys.argv[5]
step = json.loads(sys.argv[6]) if len(sys.argv) > 6 and sys.argv[6].strip() else None

def parse_rss_mib(path):
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        text = f.read()
    m = re.search(r"Maximum resident set size \(kbytes\):\s*(\d+)", text)
    return int(m.group(1)) / 1024.0 if m else None

def ratio(a, b):
    return a / b if b > 0 else 0.0

cpu_rss = parse_rss_mib(cpu_time_path)
pl_rss = parse_rss_mib(pl_time_path)

summary = {
    "cpu": cpu,
    "pl": pl,
    "comparison": {
        "price_abs_diff": abs(cpu["price"] - pl["price"]),
        "end_to_end_speedup": ratio(cpu["mean_ms"], pl["mean_ms"]),
        "train_speedup": ratio(cpu["train_ms"], pl["train_ms"]),
        "cpu_peak_rss_mib": cpu_rss,
        "pl_peak_rss_mib": pl_rss,
    },
}
if step is not None:
    summary["isolated_step"] = step

with open(out_path, "w", encoding="utf-8") as f:
    json.dump(summary, f, indent=2)

cmp = summary["comparison"]
print("\n=============== CPU (--emulate) vs. PL Comparison ===============")
print(f"PL mode         : {pl['mode']}")
print(f"CPU price       : {cpu['price']:.10f}  (SE={cpu['standard_error']:.6f})")
print(f"PL price        : {pl['price']:.10f}  (SE={pl['standard_error']:.6f})")
print(f"Price |diff|    : {cmp['price_abs_diff']:.3e}")
print(f"CPU mean        : {cpu['mean_ms']:.2f} ms  (min={cpu['min_ms']:.2f} ms)")
print(f"PL mean         : {pl['mean_ms']:.2f} ms  (min={pl['min_ms']:.2f} ms)")
print(f"End-to-end      : {cmp['end_to_end_speedup']:.2f}x  (train_ms {cmp['train_speedup']:.2f}x)")
if cpu_rss is not None and pl_rss is not None:
    print(f"Peak RSS        : cpu={cpu_rss:.1f} MiB | pl={pl_rss:.1f} MiB")
print(f"---- Stage breakdown (mean ms)      {'cpu':>10} {'pl':>10} ----")
for key in (
    "simulate_train_ms",
    "train_ms",
    "copy_ms",
    "kernel_ms",
    "sync_from_device_ms",
    "simulate_val_ms",
    "evaluate_ms",
):
    print(f"  {key:<22}           : {cpu.get(key, 0.0):10.2f} {pl.get(key, 0.0):10.2f}")
if step is not None:
    print("---- Isolated TrainStepKernel (CPU vs. PL) ----")
    print(f"  Paths x steps         : {step['paths']} x {step['steps']}")
    print(
        f"  Kernel                : cpu={step['cpu_kernel_ms']:10.2f} ms | pl={step['pl_kernel_ms']:10.2f} ms"
        f"  ({step['kernel_speedup']:.2f}x, {step['pl_ns_per_path']:.2f} ns/path)"
    )
    print(f"  PL column copy        : {step['pl_copy_ms']:10.2f} ms (overlaps the kernel)")
    print(
        f"  Total                 : cpu={step['cpu_total_ms']:10.2f} ms | pl={step['pl_total_ms']:10.2f} ms"
        f"  ({step['total_speedup']:.2f}x)"
    )
    print(f"  Max coeff |diff|      : {step['max_coeff_diff']:.3e}")
    print(f"  Max cash flow |diff|  : {step['max_cash_flow_diff']:.3e}")
print(f"Saved JSON      : {out_path}")
print("=================================================================\n")
PY
