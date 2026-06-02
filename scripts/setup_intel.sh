#!/usr/bin/env bash
# ============================================================
# scripts/setup_intel.sh
# One-shot environment bootstrap for Intel Core Ultra 9 / Arc GPU
# Run as: bash scripts/setup_intel.sh
# ============================================================
set -euo pipefail

echo "==> [1/7] Updating APT and installing system BLAS/LAPACK..."
sudo apt-get update -qq
sudo apt-get install -y \
    intel-mkl \
    libopenblas-dev \
    libblas-dev \
    liblapack-dev \
    libffi-dev \
    build-essential \
    python3-dev \
    python3-venv

echo "==> [2/7] Creating Python virtual environment..."
python3 -m venv .venv
source .venv/bin/activate

echo "==> [3/7] Upgrading pip and installing core dependencies..."
pip install --upgrade pip wheel setuptools
pip install -r requirements.txt

echo "==> [4/7] Installing Intel OpenVINO runtime (Arc GPU + NPU support)..."
pip install openvino==2024.1.0 openvino-dev==2024.1.0
# Verify GPU device detection:
python3 -c "from openvino.runtime import Core; c=Core(); print('OpenVINO devices:', c.available_devices)"

echo "==> [5/7] Configuring NumPy to link against Intel MKL..."
# Force numpy to use MKL BLAS backend — verify linkage:
python3 -c "import numpy as np; np.show_config()"
# Expected: blas_mkl_info should be populated.
# If not: pip install numpy --no-binary numpy (forces recompile against system MKL)

echo "==> [6/7] Setting up Ollama systemd service optimization..."
# Pull recommended model for options analysis (8B fits well in 16–32 GB LPDDR5X)
which ollama || { echo "ERROR: Ollama not installed. Visit https://ollama.ai/install"; exit 1; }

# Tune Ollama thread count to match Core Ultra 9 P-core count (6 P-cores = 12 threads)
# E-cores (8x) handle system tasks; bind Ollama to P-cores only:
sudo tee /etc/systemd/system/ollama.service.d/override.conf > /dev/null <<'UNIT'
[Service]
Environment="OLLAMA_NUM_PARALLEL=2"
Environment="OLLAMA_MAX_LOADED_MODELS=1"
# Bind to P-cores (logical 0-11 on Core Ultra 9); adjust if your topology differs
CPUAffinity=0-11
Environment="GOMAXPROCS=12"
UNIT

sudo systemctl daemon-reload
sudo systemctl restart ollama
echo "Ollama service restarted with P-core affinity."

echo "==> [7/7] Writing .env template..."
if [ ! -f .env ]; then
    cp config/.env.example .env
    echo ".env created from template — fill in your API keys."
fi

echo ""
echo "✅  Setup complete. Activate your environment:"
echo "    source .venv/bin/activate"
