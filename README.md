# AeroQuant — Options Screening Engine

Real-time options screening engine with local AI risk adviser. **No API key required** — uses Yahoo Finance (free, 15-min delayed data).

## Architecture

```
Yahoo Finance (yfinance)
        │  options chains polled every 60s
        ▼
  YFinanceClient
  - fetches all expiries for each symbol concurrently
  - normalises each quote into an OptionTick object
  - stores in a bounded thread-safe queue
        │
        ▼  every 60 seconds...
  MathFilterEngine
  - enriches missing Greeks via Black-Scholes (scipy + Intel MKL)
  - runs 10 filter checks against your chosen risk profile
  - returns top 5 contracts ranked by annualised return
        │
        ▼  only 2-5 contracts reach here
  OllamaClient (llama3:8b — runs locally, zero cost)
  - builds compact structured prompt
  - POSTs to http://localhost:11434
  - parses and validates JSON response
        │
        ▼
  Rich terminal table
  symbol | strike | delta/IV | annRoC% | AI recommendation | rationale
```

## Project Structure

```
AeroQuant/
├── aeroquant/
│   ├── __init__.py
│   ├── main.py
│   ├── utils/
│   │   ├── __init__.py
│   │   ├── logging.py
│   │   └── models.py
│   ├── math/
│   │   ├── __init__.py
│   │   ├── greeks.py
│   │   └── technicals.py
│   ├── ingestion/
│   │   ├── __init__.py
│   │   └── yfinance_client.py
│   ├── ai/
│   │   ├── __init__.py
│   │   └── ollama_client.py
│   └── profiles/
│       ├── __init__.py
│       └── risk_profiles.py
├── scripts/
│   └── setup_intel.sh
├── config/
│   └── .env.example
├── pyproject.toml
└── requirements.txt
```

## Quick Start

```bash
# 1. Clone and enter project
git clone https://github.com/kat2120/AeroQuant.git
cd AeroQuant

# 2. Create virtual environment
python3 -m venv .venv
source .venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Intel MKL + Ollama performance tuning (run once)
bash scripts/setup_intel.sh

# 5. Configure
cp config/.env.example .env
# No API key needed — Yahoo Finance is free

# 6. Pull Ollama model (~4.7 GB)
ollama pull llama3:8b

# 7. Run
python -m aeroquant.main --profile conservative --symbols SPY QQQ AAPL

# Math-only mode (no Ollama required)
python -m aeroquant.main --dry-run --symbols SPY QQQ
```

## Risk Profiles

| Profile      | Delta Range | DTE Window | Option Types | Min OI |
| ------------ | ----------- | ---------- | ------------ | ------ |
| conservative | 0.05–0.15   | 21–45 days | Puts only    | 500    |
| moderate     | 0.15–0.35   | 14–60 days | Calls & puts | 200    |
| aggressive   | 0.25–0.50   | 7–30 days  | Calls & puts | 100    |

## Run Tests

```bash
pytest tests/ -v
```

## Data Source

Yahoo Finance via `yfinance` library — **completely free, no API key**.

- 15-minute delayed data during market hours
- Covers all US-listed equity options
- Greeks sometimes included; missing ones computed locally via Black-Scholes

## Hardware Optimisation

Designed for Intel Core Ultra 9 (ASUS NUC 15 Pro+):

- `uvloop` replaces Python asyncio event loop (2–4× I/O throughput)
- Intel MKL BLAS for batch Greek computations (AVX-512 SIMD)
- Ollama pinned to P-cores via systemd `CPUAffinity`
