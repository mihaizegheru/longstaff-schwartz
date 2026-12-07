#!/usr/bin/env bash
# Runs lsm_serial and lsm_fpga back-to-back on identical parameters, checks
# numerical agreement, measures peak RSS, and prints a side-by-side timing &
# speedup comparison table (plus saves raw JSON under results/).
#
# Usage:
#   ./benchmark_compare.sh [--preset quick|medium|kr260] [--xclbin PATH]
#                          [--emulate] [--repo-dir DIR]

set -euo pipefail

PRESET="quick"
XCLBIN=""
FORCE_EMULATE=0
REPO_DIR="${HOME}/longstaff-schwartz"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --preset)
            PRESET="$2"
            shift 2
            ;;
        --xclbin)
            XCLBIN="$2"
            shift 2
            ;;
        --emulate)
            FORCE_EMULATE=1
            shift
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
SERIAL_BIN="${BIN_DIR}/lsm_serial"
FPGA_BIN="${BIN_DIR}/lsm_fpga"

if [[ ! -x "${SERIAL_BIN}" || ! -x "${FPGA_BIN}" ]]; then
    echo "[ERR] Binaries not found in ${BIN_DIR}. Run build_host.sh first." >&2
    exit 1
fi

case "${PRESET}" in
    quick)
        TRAIN_PATHS=50000
        PRICE_PATHS=50000
        STEPS=50
        ITERS=2
        WARMUP=1
        ;;
    medium)
        TRAIN_PATHS=250000
        PRICE_PATHS=50000
        STEPS=100
        ITERS=2
        WARMUP=0
        ;;
    kr260)
        # ~1.18 GiB Peak RSS (safe on 4 GB KR260 with 0B swap).
        TRAIN_PATHS=1000000
        PRICE_PATHS=50000
        STEPS=150
        ITERS=2
        WARMUP=0
        ;;
    *)
        echo "[ERR] Invalid preset '${PRESET}'. Use quick, medium, or kr260." >&2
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

FPGA_MODE_ARGS=()
USE_SUDO_FPGA=0
if [[ "${FORCE_EMULATE}" -eq 1 ]]; then
    FPGA_MODE_ARGS=(--emulate)
elif [[ -n "${XCLBIN}" ]]; then
    FPGA_MODE_ARGS=(--xclbin "${XCLBIN}")
else
    shopt -s nullglob
    FOUND_XCLBINS=(/lib/firmware/xilinx/lsm-fpga/*.xclbin)
    FOUND_BITBINS=(/lib/firmware/xilinx/lsm-fpga/*.bit.bin)
    shopt -u nullglob
    if [[ ${#FOUND_XCLBINS[@]} -gt 0 ]]; then
        FPGA_MODE_ARGS=(--xclbin "${FOUND_XCLBINS[0]}")
    elif [[ ${#FOUND_BITBINS[@]} -gt 0 && -e "/dev/lsm_cma" ]]; then
        if command -v xmutil >/dev/null 2>&1 &&
           ! sudo xmutil listapps 2>/dev/null | awk '$1=="lsm-fpga" && $NF != "-1" {found=1} END {exit !found}'; then
            echo "[WARN] lsm-fpga overlay is not actively loaded (run load_overlay.sh); falling back to --emulate"
            FPGA_MODE_ARGS=(--emulate)
        else
            FPGA_MODE_ARGS=(--mmio)
            USE_SUDO_FPGA=1
        fi
    else
        echo "[WARN] Neither .xclbin nor /dev/lsm_cma + .bit.bin active; falling back to --emulate"
        FPGA_MODE_ARGS=(--emulate)
    fi
fi

RESULTS_DIR="${REPO_DIR}/results"
mkdir -p "${RESULTS_DIR}"
STAMP="$(date +%Y%m%d_%H%M%S)"
TMP_SERIAL_TIME="$(mktemp)"
TMP_FPGA_TIME="$(mktemp)"
trap 'rm -f "${TMP_SERIAL_TIME}" "${TMP_FPGA_TIME}"' EXIT

run_measured() {
    local time_out="$1"
    shift
    if [[ -x "/usr/bin/time" ]]; then
        /usr/bin/time -v -o "${time_out}" "$@"
    else
        : > "${time_out}"
        "$@"
    fi
}

echo "[BENCH] Preset: ${PRESET} (train=${TRAIN_PATHS}, price=${PRICE_PATHS}, steps=${STEPS}, iters=${ITERS}, warmup=${WARMUP})"
echo "[BENCH] Running serial baseline..."
SERIAL_JSON="$(run_measured "${TMP_SERIAL_TIME}" "${SERIAL_BIN}" "${COMMON_ARGS[@]}")"

echo "[BENCH] Running FPGA backend (${FPGA_MODE_ARGS[*]})..."
if [[ "${USE_SUDO_FPGA}" -eq 1 ]]; then
    FPGA_JSON="$(run_measured "${TMP_FPGA_TIME}" sudo "${FPGA_BIN}" "${FPGA_MODE_ARGS[@]}" "${COMMON_ARGS[@]}")"
else
    FPGA_JSON="$(run_measured "${TMP_FPGA_TIME}" "${FPGA_BIN}" "${FPGA_MODE_ARGS[@]}" "${COMMON_ARGS[@]}")"
fi

OUT_FILE="${RESULTS_DIR}/kr260_compare_${PRESET}_${STAMP}.json"

python3 - "${SERIAL_JSON}" "${FPGA_JSON}" "${TMP_SERIAL_TIME}" "${TMP_FPGA_TIME}" "${OUT_FILE}" <<'PY'
import json
import re
import sys

serial_data = json.loads(sys.argv[1])
fpga_data = json.loads(sys.argv[2])
serial_time_path, fpga_time_path, out_path = sys.argv[3], sys.argv[4], sys.argv[5]

def parse_rss_mib(path):
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        text = f.read()
    m = re.search(r"Maximum resident set size \(kbytes\):\s*(\d+)", text)
    return int(m.group(1)) / 1024.0 if m else None

serial_rss = parse_rss_mib(serial_time_path)
fpga_rss = parse_rss_mib(fpga_time_path)

price_diff = abs(serial_data["price"] - fpga_data["price"])
speedup = serial_data["mean_ms"] / fpga_data["mean_ms"] if fpga_data["mean_ms"] > 0 else 0.0

summary = {
    "serial": serial_data,
    "fpga": fpga_data,
    "comparison": {
        "price_abs_diff": price_diff,
        "end_to_end_speedup": speedup,
        "serial_peak_rss_mib": serial_rss,
        "fpga_peak_rss_mib": fpga_rss,
    },
}

with open(out_path, "w", encoding="utf-8") as f:
    json.dump(summary, f, indent=2)

print("\n================ Serial vs. FPGA Comparison ================")
print(f"Mode            : {fpga_data['mode']}")
print(f"Serial Price    : {serial_data['price']:.10f}  (SE={serial_data['standard_error']:.6f})")
print(f"FPGA Price      : {fpga_data['price']:.10f}  (SE={fpga_data['standard_error']:.6f})")
print(f"Price |Diff|    : {price_diff:.3e}")
print(f"Serial Mean     : {serial_data['mean_ms']:.2f} ms  (min={serial_data['min_ms']:.2f} ms)")
print(f"FPGA Mean       : {fpga_data['mean_ms']:.2f} ms  (min={fpga_data['min_ms']:.2f} ms)")
print(f"End-to-End Speed: {speedup:.2f}x")
if serial_rss is not None and fpga_rss is not None:
    print(f"Peak RSS        : serial={serial_rss:.1f} MiB | fpga={fpga_rss:.1f} MiB")
print("---- FPGA Stage Breakdown (mean ms) ----")
for key in (
    "simulate_train_ms",
    "train_ms",
    "sync_to_device_ms",
    "kernel_ms",
    "sync_from_device_ms",
    "simulate_val_ms",
    "evaluate_ms",
):
    if key in fpga_data:
        print(f"  {key:<22}: {fpga_data[key]:10.2f} ms")
print(f"Saved JSON      : {out_path}")
print("============================================================\n")
PY
