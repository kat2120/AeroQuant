#!/usr/bin/env bash
# ─────────────────────────────────────────────────────────────────────────────
#  AeroQuant — Intel Core Ultra 9 Performance Setup
#  Run once after installing dependencies:  bash scripts/setup_intel.sh
# ─────────────────────────────────────────────────────────────────────────────
set -euo pipefail

CYAN='\033[0;36m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
NC='\033[0m'

info()    { echo -e "${CYAN}[INFO]${NC}  $*"; }
success() { echo -e "${GREEN}[OK]${NC}    $*"; }
warn()    { echo -e "${YELLOW}[WARN]${NC}  $*"; }
error()   { echo -e "${RED}[ERROR]${NC} $*"; exit 1; }

echo ""
echo -e "${CYAN}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"
echo -e "${CYAN}  AeroQuant — Intel Core Ultra 9 Performance Setup${NC}"
echo -e "${CYAN}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"
echo ""

# ── 1. Detect CPU topology ────────────────────────────────────────────────────
info "Detecting CPU topology…"

TOTAL_CORES=$(nproc)
info "Total logical CPUs: $TOTAL_CORES"

# Core Ultra 9 has 6 P-cores (HT = 12 threads) + E-cores
# Use logical CPUs 0-11 for P-cores (adjust if your topology differs)
P_CORE_THREADS="0-11"
info "P-core thread range: $P_CORE_THREADS (adjust in script if needed)"

# ── 2. Verify Intel MKL is the active BLAS ───────────────────────────────────
info "Checking BLAS/LAPACK linkage…"

VENV_PYTHON=""
if [ -f ".venv/bin/python3" ]; then
    VENV_PYTHON=".venv/bin/python3"
elif [ -f ".venv/bin/python" ]; then
    VENV_PYTHON=".venv/bin/python"
else
    warn "Virtual environment not found at .venv/ — skipping MKL check."
    warn "Run: python3 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt"
fi

if [ -n "$VENV_PYTHON" ]; then
    MKL_CHECK=$($VENV_PYTHON -c "
import numpy as np
config = np.__config__.blas_opt_info if hasattr(np.__config__, 'blas_opt_info') else {}
libs = str(config)
if 'mkl' in libs.lower():
    print('MKL')
else:
    import subprocess, sys
    result = subprocess.run(['ldd', sys.executable], capture_output=True, text=True)
    if 'mkl' in result.stdout.lower():
        print('MKL')
    else:
        print('OTHER')
" 2>/dev/null || echo "UNKNOWN")

    if [ "$MKL_CHECK" = "MKL" ]; then
        success "NumPy is linked against Intel MKL ✓"
    else
        warn "NumPy is NOT using Intel MKL."
        warn "Install Intel MKL: sudo apt-get install intel-mkl"
        warn "Then re-run: sudo update-alternatives --config libblas.so.3"
    fi
fi

# ── 3. Configure Ollama systemd service for P-cores ──────────────────────────
info "Configuring Ollama systemd service…"

OLLAMA_OVERRIDE_DIR="/etc/systemd/system/ollama.service.d"
OLLAMA_OVERRIDE_FILE="$OLLAMA_OVERRIDE_DIR/aeroquant.conf"

if systemctl list-unit-files ollama.service &>/dev/null; then
    sudo mkdir -p "$OLLAMA_OVERRIDE_DIR"
    sudo tee "$OLLAMA_OVERRIDE_FILE" > /dev/null << EOF
[Service]
# Pin Ollama to P-cores for consistent inference latency
CPUAffinity=$P_CORE_THREADS
# Match Go runtime thread count to P-core count
Environment=GOMAXPROCS=12
# Intel thread count for oneDNN (Ollama's internal math)
Environment=OMP_NUM_THREADS=6
EOF
    sudo systemctl daemon-reload
    sudo systemctl restart ollama 2>/dev/null || true
    success "Ollama service pinned to CPUs $P_CORE_THREADS"
else
    warn "Ollama systemd service not found — skipping CPU affinity config."
    warn "Install Ollama: curl -fsSL https://ollama.ai/install.sh | sh"
fi

# ── 4. Set MKL thread environment in .env ───────────────────────────────────
info "Updating .env with Intel thread counts…"

ENV_FILE=".env"
if [ -f "$ENV_FILE" ]; then
    # Update existing values
    sed -i 's/^MKL_NUM_THREADS=.*/MKL_NUM_THREADS=6/'        "$ENV_FILE"
    sed -i 's/^OMP_NUM_THREADS=.*/OMP_NUM_THREADS=6/'        "$ENV_FILE"
    sed -i 's/^NUMEXPR_NUM_THREADS=.*/NUMEXPR_NUM_THREADS=6/' "$ENV_FILE"
    success "Updated MKL thread counts in .env"
else
    warn ".env not found — copy config/.env.example to .env first."
fi

# ── 5. Python package quick-check ────────────────────────────────────────────
info "Verifying Python package imports…"

if [ -n "$VENV_PYTHON" ]; then
    $VENV_PYTHON - << 'PYEOF'
packages = ["uvloop", "yfinance", "pandas", "numpy", "scipy", "pydantic", "structlog", "rich", "httpx"]
failed = []
for pkg in packages:
    try:
        __import__(pkg)
    except ImportError:
        failed.append(pkg)
if failed:
    print(f"MISSING: {', '.join(failed)}")
    print("Run: pip install -r requirements.txt")
else:
    print(f"All {len(packages)} packages installed ✓")
PYEOF
fi

# ── Done ──────────────────────────────────────────────────────────────────────
echo ""
echo -e "${GREEN}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"
echo -e "${GREEN}  Setup complete. Next steps:${NC}"
echo -e "${GREEN}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"
echo ""
echo "  1.  source .venv/bin/activate"
echo "  2.  cp config/.env.example .env  (if not done already)"
echo "  3.  ollama pull llama3:8b"
echo "  4.  python -m aeroquant.main --profile conservative --symbols SPY QQQ AAPL"
echo "  5.  python -m aeroquant.main --dry-run --symbols SPY  # test without Ollama"
echo ""
