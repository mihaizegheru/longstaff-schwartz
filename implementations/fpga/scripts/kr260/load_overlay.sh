#!/usr/bin/env bash
# Installs Kria KR260 overlay artifacts into /lib/firmware/xilinx/<app-name>/
# and hot-loads the PL bitstream via xmutil (no SD/QSPI reflashing required).
# If pl.dtsi is present without a precompiled .dtbo, compiles it on-board via dtc.
#
# Usage:
#   ./load_overlay.sh [app-name] [firmware-staging-dir]

set -euo pipefail

APP_NAME="${1:-lsm-fpga}"
# Under sudo, $HOME is /root; use the invoking user's home for the staging dir.
USER_HOME="${HOME}"
if [[ -n "${SUDO_USER:-}" ]]; then
    USER_HOME="$(getent passwd "${SUDO_USER}" | cut -d: -f6)"
fi
STAGE_DIR="${2:-${USER_HOME}/lsm-fpga-deploy/firmware}"
DEST_DIR="/lib/firmware/xilinx/${APP_NAME}"

reload_app() {
    echo "[KR260] Unloading currently active overlay (if any)..."
    sudo xmutil unloadapp || true

    echo "[KR260] Loading '${APP_NAME}'..."
    sudo xmutil loadapp "${APP_NAME}"

    echo "[KR260] Active overlays:"
    sudo xmutil listapps
}

if [[ ! -d "${STAGE_DIR}" ]]; then
    if [[ -d "${DEST_DIR}" ]]; then
        echo "[KR260] No staging dir at ${STAGE_DIR}; reloading installed ${DEST_DIR}"
        reload_app
        exit 0
    fi
    echo "[ERR] Staging directory does not exist: ${STAGE_DIR}" >&2
    exit 1
fi

if [[ -f "${STAGE_DIR}/pl.dtsi" ]]; then
    if ! command -v dtc >/dev/null 2>&1; then
        echo "[KR260] Installing device-tree-compiler to compile pl.dtsi -> ${APP_NAME}.dtbo..."
        sudo apt-get update && sudo apt-get install -y device-tree-compiler
    fi
    rm -f "${STAGE_DIR}"/*.dtbo
    echo "[KR260] Compiling ${STAGE_DIR}/pl.dtsi -> ${STAGE_DIR}/${APP_NAME}.dtbo"
    dtc -@ -O dtb -o "${STAGE_DIR}/${APP_NAME}.dtbo" "${STAGE_DIR}/pl.dtsi"
fi

echo "[KR260] Installing overlay '${APP_NAME}' from ${STAGE_DIR} -> ${DEST_DIR}"
sudo mkdir -p "${DEST_DIR}"

shopt -s nullglob
FILES=("${STAGE_DIR}"/*.xclbin "${STAGE_DIR}"/*.bit.bin "${STAGE_DIR}"/*.dtbo "${STAGE_DIR}"/shell.json)
shopt -u nullglob

if [[ ${#FILES[@]} -eq 0 ]]; then
    echo "[ERR] No overlay files (.xclbin, .bit.bin, .dtbo, shell.json) found in ${STAGE_DIR}" >&2
    exit 1
fi

sudo cp -v "${FILES[@]}" "${DEST_DIR}/"

reload_app

echo "[KR260] XRT device status:"
xrt-smi examine || true
