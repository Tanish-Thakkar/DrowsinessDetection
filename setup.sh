#!/usr/bin/env bash
# =============================================================================
# setup.sh — DrowseGuard Raspberry Pi 5 Setup Script
# Run once after cloning to install all dependencies and configure the system.
# Usage: chmod +x setup.sh && sudo ./setup.sh
# =============================================================================

set -euo pipefail

BOLD='\033[1m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
NC='\033[0m'  # No Colour

info()    { echo -e "${GREEN}[INFO]${NC} $*"; }
warn()    { echo -e "${YELLOW}[WARN]${NC} $*"; }
error()   { echo -e "${RED}[ERROR]${NC} $*"; exit 1; }
heading() { echo -e "\n${BOLD}=== $* ===${NC}"; }

# ── 0. Sanity checks ──────────────────────────────────────────────────────────
[[ "$(id -u)" -ne 0 ]] && error "Run as root: sudo ./setup.sh"
[[ "$(uname -m)" != "aarch64" ]] && warn "Not ARM64 — GPIO steps will be skipped."

IS_ARM64=false
[[ "$(uname -m)" == "aarch64" ]] && IS_ARM64=true

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
EDGE_DIR="${SCRIPT_DIR}/edge"

# ── 1. System packages ────────────────────────────────────────────────────────
heading "System packages"
apt-get update -qq
apt-get install -y --no-install-recommends \
    python3-pip python3-venv python3-dev \
    libopencv-dev libatlas-base-dev \
    libjpeg-dev libpng-dev libwebp-dev \
    libprotobuf-dev protobuf-compiler \
    ffmpeg v4l-utils \
    git curl wget \
    libgpio2 pigpio   # Pi GPIO support
info "System packages installed."

# ── 2. Camera / V4L2 setup ────────────────────────────────────────────────────
heading "Camera configuration"
if $IS_ARM64; then
    # Enable Pi camera in /boot/config.txt if not already present
    if ! grep -q "start_x=1" /boot/config.txt 2>/dev/null; then
        echo "start_x=1" >> /boot/config.txt
        echo "gpu_mem=128" >> /boot/config.txt
        info "Pi camera enabled in /boot/config.txt"
    fi
    # Add current user to video group
    SUDO_USER="${SUDO_USER:-pi}"
    usermod -aG video "${SUDO_USER}" && info "User '${SUDO_USER}' added to video group."
fi

# ── 3. Python virtual environment ─────────────────────────────────────────────
heading "Python virtual environment"
VENV_DIR="${SCRIPT_DIR}/.venv"
if [[ ! -d "${VENV_DIR}" ]]; then
    python3 -m venv "${VENV_DIR}"
    info "Virtual environment created at ${VENV_DIR}"
fi
source "${VENV_DIR}/bin/activate"
pip install --upgrade pip setuptools wheel -q

# ── 4. Python dependencies ────────────────────────────────────────────────────
heading "Python dependencies"
pip install -r "${SCRIPT_DIR}/requirements.txt" \
    --extra-index-url https://www.piwheels.org/simple \
    --prefer-binary \
    -q
info "Python packages installed."

# ── 5. Credentials directory ──────────────────────────────────────────────────
heading "Credentials & model directories"
mkdir -p "${EDGE_DIR}/credentials"
mkdir -p "${EDGE_DIR}/model"
mkdir -p "${EDGE_DIR}/logs"

if [[ ! -f "${EDGE_DIR}/credentials/firebase_service_account.json" ]]; then
    warn "Firebase credentials not found."
    warn "Place your service account JSON at:"
    warn "  ${EDGE_DIR}/credentials/firebase_service_account.json"
fi

if [[ ! -f "${EDGE_DIR}/model/drowseguard_tcn.tflite" ]]; then
    warn "TFLite model not found."
    warn "Export it with: python model_training/export_tflite.py --quantize"
    warn "Then copy to: ${EDGE_DIR}/model/drowseguard_tcn.tflite"
fi

# ── 6. GPIO permissions ───────────────────────────────────────────────────────
if $IS_ARM64; then
    heading "GPIO permissions"
    SUDO_USER="${SUDO_USER:-pi}"
    usermod -aG gpio "${SUDO_USER}"
    # Enable pigpiod daemon for PWM
    systemctl enable pigpiod && systemctl start pigpiod
    info "GPIO permissions configured."
fi

# ── 7. Systemd service (optional auto-start) ──────────────────────────────────
heading "Systemd service"
SERVICE_FILE="/etc/systemd/system/drowseguard.service"
cat > "${SERVICE_FILE}" << EOF
[Unit]
Description=DrowseGuard Edge — Driver Fatigue Monitor
After=network.target

[Service]
Type=simple
User=${SUDO_USER:-pi}
WorkingDirectory=${EDGE_DIR}
ExecStart=${VENV_DIR}/bin/python ${EDGE_DIR}/main.py
Restart=on-failure
RestartSec=10
StandardOutput=journal
StandardError=journal

[Install]
WantedBy=multi-user.target
EOF

systemctl daemon-reload
info "Systemd service installed at ${SERVICE_FILE}"
info "To enable auto-start on boot: sudo systemctl enable drowseguard"
info "To start now:                  sudo systemctl start drowseguard"

# ── 8. Done ───────────────────────────────────────────────────────────────────
heading "Setup complete!"
echo -e "${GREEN}"
echo "  DrowseGuard Edge is ready."
echo ""
echo "  Next steps:"
echo "  1. Copy Firebase credentials → edge/credentials/firebase_service_account.json"
echo "  2. Copy TFLite model         → edge/model/drowseguard_tcn.tflite"
echo "  3. Start manually:             source .venv/bin/activate && cd edge && python main.py"
echo "  4. Or auto-start:              sudo systemctl enable --now drowseguard"
echo -e "${NC}"
