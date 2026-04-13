# GEX Dashboard

Gamma Exposure (GEX) visualizer for options trading. Supports multiple data providers (Yahoo Finance, Tradier, IB TWS). Computes Black-Scholes gamma locally (or uses Tradier's ORATS greeks) and displays GEX profiles with toggleable layers (Net GEX, AG, OI, Volume, Power Zone) and key levels (gamma flip, call wall, put wall) in a dark-themed Dash web app.

## Architecture

Two-file Python app:

- **app.py** — Dash application: layout, callbacks, Plotly chart builders. Three main callbacks: connect/disconnect TWS, fetch GEX data (dispatches to selected provider), update charts with layer toggles. State passed between callbacks via `dcc.Store` (JSON-serialized DataFrames).
- **ib_data.py** — Data layer with three providers:
  - `fetch_gex_yfinance()` — free, no account needed
  - `fetch_gex_tradier()` — REST API with greeks from ORATS
  - `IBClient.fetch_gex()` — IB spot price + yfinance chain
  - `fetch_gex()` — unified dispatcher that routes to the selected provider
  - `compute_key_levels()` — total GEX, gamma flip, call/put walls

No database. All data is in-memory per session.

## Tech Stack

- Python 3.12+, Dash, Dash Bootstrap Components (Darkly theme), Plotly
- pandas, numpy, scipy (Black-Scholes), yfinance, ib_insync, requests
- nest_asyncio (ib_insync async compatibility inside Flask threads)

## Running

```
pip install dash dash-bootstrap-components plotly pandas numpy yfinance ib_insync scipy nest_asyncio requests
python app.py
# Opens at http://localhost:8051
```

Works out of the box with Yahoo Finance (default). IB TWS and Tradier are optional.

## Data Providers

### Yahoo Finance (default)
No setup needed. Free. Spot + option chains from yfinance, gamma computed locally via Black-Scholes.

### Tradier
Set the `TRADIER_TOKEN` environment variable before starting:
```
export TRADIER_TOKEN="your-api-token-here"
python app.py
```
For sandbox (paper trading), also set:
```
export TRADIER_BASE="https://sandbox.tradier.com"
```
Get your token at https://web.tradier.com/user/api. Tradier returns greeks (gamma) from ORATS directly.

### IB TWS
Requires IB TWS running locally on port 7496 with API enabled. Click "Connect" in the dashboard first. Uses IB for spot price, falls back to yfinance for option chains.

## Key Concepts

- **GEX** = gamma x open_interest x multiplier x spot^2 x 0.01. Put GEX is negated.
- **Gamma Flip** — strike where cumulative GEX crosses zero (key support/resistance level).
- **Call Wall** — strike with maximum call GEX. **Put Wall** — strike with minimum (most negative) put GEX.
- Risk-free rate hardcoded at `RISK_FREE_RATE = 0.043` in ib_data.py.

## Supported Symbols

SPX, SPY, QQQ, IWM, NVDA, AAPL, TSLA, AMZN — configured in `SYMBOL_CONFIG` dict in ib_data.py.

## Configuration

Hardcoded in source (no config file):
- IB host/port/client_id: `127.0.0.1:7496`, client_id `10` (app.py:32)
- Server: `0.0.0.0:8051` (app.py:765)
- Default expiry range: 45 days, strike range: +/-10% of spot
- Tradier config via env vars: `TRADIER_TOKEN`, `TRADIER_BASE`

## No Tests

No test suite. Manual browser testing only.
