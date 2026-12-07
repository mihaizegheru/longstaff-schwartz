#!/usr/bin/env bash
# Native ARM64 build helper for the Kria KR260 (Ubuntu 24.04, g++ 13.3.0, XRT 2.18.0).
# Compiles:
#   1. lsm_serial  - serial baseline for on-board timing comparisons
#   2. lsm_fpga    - PS/XRT host binary (links XRT 2.18.0 when /usr/include/xrt exists)
#   3. lsm_fpga_tb - standalone HLS kernel verification testbench
#
# Usage:
#   ./build_host.sh [repo-dir]

set -euo pipefail

REPO_DIR="${1:-$HOME/longstaff-schwartz}"
OUT_DIR="${REPO_DIR}/build-kr260"

if [[ ! -d "${REPO_DIR}/common" ]]; then
    echo "[ERR] Repo not found at ${REPO_DIR}" >&2
    exit 1
fi

mkdir -p "${OUT_DIR}"

CXX="${CXX:-g++}"
CXXFLAGS="-std=c++23 -O3 -DNDEBUG -march=armv8-a+crc+crypto -I${REPO_DIR}"

echo "[KR260] Building serial baseline binary -> ${OUT_DIR}/lsm_serial"
${CXX} ${CXXFLAGS} \
    "${REPO_DIR}/common/option.cc" \
    "${REPO_DIR}/implementations/serial/regression.cc" \
    "${REPO_DIR}/implementations/serial/longstaff_schwartz.cc" \
    "${REPO_DIR}/implementations/serial/cli.cc" \
    "${REPO_DIR}/implementations/serial/main.cc" \
    -o "${OUT_DIR}/lsm_serial"

XRT_FLAGS=()
XRT_LIBS=()
if [[ -d "/usr/include/xrt" ]]; then
    echo "[KR260] XRT headers detected at /usr/include/xrt; enabling XRT host backend"
    XRT_FLAGS+=(-DLSM_FPGA_ENABLE_XRT -I/usr/include/xrt)
    XRT_LIBS+=(-lxrt_coreutil -pthread)
else
    echo "[KR260] /usr/include/xrt not found; building lsm_fpga in CPU-emulation-only mode"
fi

echo "[KR260] Building FPGA PS/XRT host binary -> ${OUT_DIR}/lsm_fpga"
${CXX} ${CXXFLAGS} -Wno-unknown-pragmas -Wno-unused-label "${XRT_FLAGS[@]}" \
    "${REPO_DIR}/common/option.cc" \
    "${REPO_DIR}/implementations/fpga/hls/fit_quadratic_kernel.cc" \
    "${REPO_DIR}/implementations/fpga/xrt_regression.cc" \
    "${REPO_DIR}/implementations/fpga/longstaff_schwartz.cc" \
    "${REPO_DIR}/implementations/fpga/main.cc" \
    -o "${OUT_DIR}/lsm_fpga" \
    "${XRT_LIBS[@]}"

echo "[KR260] Building HLS kernel functional testbench -> ${OUT_DIR}/lsm_fpga_tb"
${CXX} -std=c++17 -O3 -DNDEBUG -Wno-unknown-pragmas -Wno-unused-label -I"${REPO_DIR}" \
    "${REPO_DIR}/implementations/fpga/hls/fit_quadratic_kernel.cc" \
    "${REPO_DIR}/implementations/fpga/hls/fit_quadratic_tb.cc" \
    -o "${OUT_DIR}/lsm_fpga_tb"

echo "[KR260] Building isolated FitQuadratic benchmark -> ${OUT_DIR}/lsm_fit_bench"
${CXX} ${CXXFLAGS} -Wno-unknown-pragmas -Wno-unused-label "${XRT_FLAGS[@]}" \
    "${REPO_DIR}/implementations/serial/regression.cc" \
    "${REPO_DIR}/implementations/fpga/hls/fit_quadratic_kernel.cc" \
    "${REPO_DIR}/implementations/fpga/xrt_regression.cc" \
    "${REPO_DIR}/implementations/fpga/scripts/kr260/fit_bench.cc" \
    -o "${OUT_DIR}/lsm_fit_bench" \
    "${XRT_LIBS[@]}"

CMA_DIR="${REPO_DIR}/implementations/fpga/scripts/kr260/lsm_cma"
if [[ -d "${CMA_DIR}" && -d "/lib/modules/$(uname -r)/build" ]]; then
    echo "[KR260] Building & loading /dev/lsm_cma kernel module..."
    make -C "${CMA_DIR}"
    if lsmod | grep -q "^lsm_cma "; then
        sudo rmmod lsm_cma
    fi
    sudo insmod "${CMA_DIR}/lsm_cma.ko"
else
    echo "[WARN] Skipping /dev/lsm_cma build: /lib/modules/$(uname -r)/build not found."
    echo "       Install headers with: sudo apt-get install -y linux-headers-$(uname -r)"
fi

echo "[KR260] Running kernel verification on ARM64..."
"${OUT_DIR}/lsm_fpga_tb"

echo "[KR260] Done. Example commands (1M paths x 150 steps, ~1.18 GiB RSS):"
echo "  Serial:    ${OUT_DIR}/lsm_serial --option put --spot 28 --strike 40 --rate 0.06 --dividend 0 --volatility 0.3 --maturity 2 --training-paths 1000000 --pricing-paths 50000 --steps 150 --seed 42 --iterations 2 --warmup 0"
echo "  FPGA MMIO: sudo ${OUT_DIR}/lsm_fpga --mmio --option put --spot 28 --strike 40 --rate 0.06 --dividend 0 --volatility 0.3 --maturity 2 --training-paths 1000000 --pricing-paths 50000 --steps 150 --seed 42 --iterations 2 --warmup 0"
