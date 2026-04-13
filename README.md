# GEX Dashboard

Gamma Exposure (GEX) visualizer for options trading. Displays GEX profiles with toggleable layers and key levels in a dark-themed Dash web app.

## Features

- **Multiple data providers**: Yahoo Finance (free, default), Tradier (ORATS greeks), IB TWS
- **Multi-expiry selection**: Pick individual expiry dates or use presets (0DTE, Week, Monthly, All)
- **Toggle layers**: Net GEX, Aggregate Gamma, Call/Put OI, Call/Put Volume, Power Zone
- **Key levels**: Gamma Flip, Call Wall, Put Wall, Total Net GEX
- **Interactive charts**: Zoom, pan, hover tooltips, strike range slider

## Quick Start

```bash
pip install dash dash-bootstrap-components plotly pandas numpy yfinance ib_insync scipy nest_asyncio requests
python app.py
```

Open http://localhost:8051 in your browser. Works out of the box with Yahoo Finance.

## Data Providers

### Yahoo Finance (default)

No setup needed. Free. Spot price and option chains from yfinance, gamma computed locally via Black-Scholes.

### Tradier

Set `TRADIER_TOKEN` before starting:

```bash
export TRADIER_TOKEN="your-api-token-here"
python app.py
```

For sandbox, also set:

```bash
export TRADIER_BASE="https://sandbox.tradier.com"
```

Get your token at https://web.tradier.com/user/api. Tradier returns greeks (gamma) from ORATS directly.

### IB TWS

Requires IB TWS running locally on port 7496 with API enabled. Uses IB for spot price, falls back to yfinance for option chains.

## Supported Symbols

SPX, SPY, QQQ, IWM, NVDA, AAPL, TSLA, AMZN

## Key Concepts

- **GEX** = gamma x open_interest x multiplier x spot^2 x 0.01. Put GEX is negated.
- **Gamma Flip** — strike where per-strike net GEX crosses zero nearest to spot price.
- **Call Wall** — strike with maximum call GEX. **Put Wall** — strike with most negative put GEX.

## Architecture

Two-file Python app:

- **app.py** — Dash application: layout, callbacks, Plotly chart builders
- **ib_data.py** — Data layer: provider functions, Black-Scholes gamma, key level computation

## Tech Stack

Python 3.12+, Dash, Dash Bootstrap Components (Darkly theme), Plotly, pandas, numpy, scipy, yfinance, ib_insync, requests
