# Options Screener & AI Risk Adviser

Real-time options screening engine with local AI risk evaluation.  
Built for Intel Core Ultra 9 (NUC 15 Pro+) on Debian GNU/Linux.

```
WebSocket feed (Polygon.io)
        │  raw option quotes (NBBO ticks)
        ▼
┌──────────────────────────┐
│  PolygonOptionsClient    │  asyncio + uvloop + bounded queue (2,048 ticks)
│  (ingestion layer)       │  ← reconnects automatically with exponential back-off
└────────────┬─────────────┘
             │  OptionTick (Pydantic-validated)
             ▼
┌──────────────────────────┐
│  MathFilterEngine        │  Black-Scholes Greeks (SciPy + Intel MKL)
│  (profiles layer)        │  Delta / IV / OI / Volume / Spread / DTE / ROC filters
│                          │  Risk profiles: Conservative │ Moderate │ Aggressive
└────────────┬─────────────┘
             │  CandidateContract[0..5]  (top-ranked by annualised premium)
             ▼
┌──────────────────────────┐
│  OllamaClient            │  async aiohttp → localhost:11434
│  + PromptBuilder         │  llama3:8b, temp=0.15, max_tokens=512
│  (ai layer)              │  Returns structured JSON → AIEvaluation[]
└────────────┬─────────────┘
             │
             ▼
      Rich terminal table  (→ swap for DB / webhook / Telegram alert)
```

---

## Quick Start

```bash
# 1. Clone and enter project
git clone <repo> optionscreener && cd optionscreener

# 2. Bootstrap environment (installs deps, sets up Ollama P-core affinity)
bash scripts/setup_intel.sh

# 3. Activate venv and configure secrets
source .venv/bin/activate
cp config/.env.example .env
$EDITOR .env   # set POLYGON_API_KEY and OLLAMA_MODEL

# 4. Pull your Ollama model
ollama pull llama3:8b

# 5. Run (conservative profile, SPY + QQQ + AAPL)
python -m optionscreener.main --profile conservative --symbols SPY QQQ AAPL
```

---

## Directory Structure

```
optionscreener/
├── optionscreener/
│   ├── __init__.py
│   ├── main.py                    ← orchestration loop + CLI entry point
│   ├── ingestion/
│   │   ├── __init__.py
│   │   ├── base.py                ← BaseDataClient (abstract, reconnection loop)
│   │   └── polygon_client.py      ← Polygon.io WebSocket adapter
│   ├── math/
│   │   ├── __init__.py
│   │   ├── greeks.py              ← Black-Scholes: price, delta, gamma, theta, vega, IV
│   │   └── technicals.py          ← RSI, VWAP, SMA, support/resistance, UnderlyingContext
│   ├── profiles/
│   │   ├── __init__.py
│   │   └── risk_profiles.py       ← RiskBoundary dataclasses + MathFilterEngine
│   ├── ai/
│   │   ├── __init__.py
│   │   └── ollama_client.py       ← PromptBuilder + OllamaClient (aiohttp)
│   └── utils/
│       ├── __init__.py
│       ├── models.py              ← Pydantic models: OptionTick, CandidateContract, AIEvaluation
│       └── logging.py             ← structlog bootstrap (JSON / console)
├── config/
│   └── .env.example               ← Environment variable template
├── scripts/
│   └── setup_intel.sh             ← One-shot Debian + Intel MKL + Ollama setup
├── tests/
│   ├── unit/
│   │   └── test_greeks_and_filter.py
│   └── integration/
├── pyproject.toml
└── requirements.txt
```

---

## Intel Core Ultra 9 Acceleration Notes

| Layer | Acceleration |
|-------|-------------|
| NumPy / SciPy (Greeks) | Intel MKL BLAS via `intel-mkl` apt package. Set `MKL_NUM_THREADS=6` (P-cores only). |
| asyncio I/O loop | `uvloop` — libuv event loop, ~2-4x over stdlib asyncio on Linux. |
| Ollama inference | `llama3:8b` runs fully in RAM on LPDDR5X. Set `CPUAffinity=0-11` in systemd override to pin to P-cores. |
| OpenVINO (optional) | Intel Arc GPU inference. Run `setup_intel.sh` to install. Best for quantised models (Q4). |
| Ollama thread count | `OLLAMA_NUM_PARALLEL=2`, `GOMAXPROCS=12` matches P-core thread count. |

---

## Risk Profile Filter Boundaries

| Criterion | Conservative | Moderate | Aggressive |
|-----------|-------------|---------|-----------|
| abs(Δ) range | 0.05 – 0.15 | 0.15 – 0.35 | 0.30 – 0.55 |
| IV range | 12% – 55% | 15% – 90% | 20% – 300% |
| Min Open Interest | 2,000 | 500 | 100 |
| Min Daily Volume | 500 | 100 | 25 |
| Max Bid-Ask Spread | 8% | 15% | 25% |
| DTE window | 21 – 45 days | 14 – 60 days | 7 – 30 days |
| Underlying universe | 20 large-cap + ETFs | Unrestricted | Unrestricted |
| Option types | Puts only (CSP) | Calls + Puts | Calls + Puts |
| Min annualised ROC | 8% | 5% | None |

---

## Extending the System

**Add a new data provider (e.g. Alpaca):**
1. Create `optionscreener/ingestion/alpaca_client.py`
2. Subclass `BaseDataClient`
3. Implement the 5 abstract methods
4. Wire it in `main.py` based on `DATA_PROVIDER` env var

**Add a new risk profile:**
1. Add a new entry to the `PROFILES` dict in `risk_profiles.py`
2. Instantiate the `RiskBoundary` dataclass with your bounds
3. Add the new `RiskProfile` enum value in `models.py`
No other code changes needed.

**Swap the AI model:**
Set `OLLAMA_MODEL=mistral:7b` (or any Ollama tag) in `.env` — no code changes.

---

## Running Tests

```bash
pytest tests/ -v --cov=optionscreener
```
