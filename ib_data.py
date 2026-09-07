"""
Data layer for GEX Dashboard — multiple provider support.

Providers:
  - Yahoo Finance:  yfinance (free, no account needed)
  - Tradier:        REST API (free sandbox, paid production — requires API token)
  - IB TWS:         Interactive Brokers (spot price only, options via yfinance)

Gamma is always computed locally via Black-Scholes when the provider
does not supply it directly (yfinance, IB). Tradier returns greeks
from ORATS, so we use those directly.
"""

import logging
import math
import os
from datetime import date, datetime, timedelta
from typing import Optional, Tuple

import numpy as np
import pandas as pd
import requests
import yfinance as yf
from ib_insync import IB, Index, Option, Stock, util
from scipy.stats import norm

logger = logging.getLogger(__name__)
util.logToConsole(logging.WARNING)

# ---------------------------------------------------------------------------
# Symbol config
# ---------------------------------------------------------------------------
SYMBOL_CONFIG = {
    "SPX":  {"sec_type": "IND", "exchange": "CBOE",  "currency": "USD", "multiplier": 100, "yf": "^SPX"},
    "SPY":  {"sec_type": "STK", "exchange": "SMART", "currency": "USD", "multiplier": 100, "yf": "SPY"},
    "QQQ":  {"sec_type": "STK", "exchange": "SMART", "currency": "USD", "multiplier": 100, "yf": "QQQ"},
    "IWM":  {"sec_type": "STK", "exchange": "SMART", "currency": "USD", "multiplier": 100, "yf": "IWM"},
    "NVDA": {"sec_type": "STK", "exchange": "SMART", "currency": "USD", "multiplier": 100, "yf": "NVDA"},
    "AAPL": {"sec_type": "STK", "exchange": "SMART", "currency": "USD", "multiplier": 100, "yf": "AAPL"},
    "TSLA": {"sec_type": "STK", "exchange": "SMART", "currency": "USD", "multiplier": 100, "yf": "TSLA"},
    "AMZN": {"sec_type": "STK", "exchange": "SMART", "currency": "USD", "multiplier": 100, "yf": "AMZN"},
}

RISK_FREE_RATE = 0.043   # ~4.3% — update as needed


# ---------------------------------------------------------------------------
# Black-Scholes helpers
# ---------------------------------------------------------------------------

def _bs_gamma(S: float, K: float, T: float, sigma: float, r: float = RISK_FREE_RATE) -> float:
    """Black-Scholes gamma. Returns 0 on bad inputs."""
    if T <= 0 or sigma <= 0 or S <= 0 or K <= 0:
        return 0.0
    try:
        d1 = (math.log(S / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * math.sqrt(T))
        return norm.pdf(d1) / (S * sigma * math.sqrt(T))
    except Exception:
        return 0.0


def _bs_delta(S: float, K: float, T: float, sigma: float, right: str,
              r: float = RISK_FREE_RATE) -> float:
    """Black-Scholes delta (calls positive, puts negative). Returns 0 on bad inputs."""
    if T <= 0 or sigma <= 0 or S <= 0 or K <= 0:
        return 0.0
    try:
        d1 = (math.log(S / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * math.sqrt(T))
        call_delta = norm.cdf(d1)
        return call_delta if right == "C" else call_delta - 1.0
    except Exception:
        return 0.0


# ---------------------------------------------------------------------------
# Common aggregation (rows → GEX DataFrame)
# ---------------------------------------------------------------------------

def _aggregate_gex(rows: list, symbol: str) -> pd.DataFrame:
    """Aggregate per-contract rows into per-strike GEX DataFrame."""
    raw = pd.DataFrame(rows)

    call_mask = raw.right == "C"
    put_mask  = raw.right == "P"

    call_gex = raw[call_mask].groupby("strike")["gex"].sum()
    put_gex  = raw[put_mask].groupby("strike")["gex"].sum()
    net_gex  = raw.groupby("strike")["gex"].sum()
    call_oi  = raw[call_mask].groupby("strike")["oi"].sum()
    put_oi   = raw[put_mask].groupby("strike")["oi"].sum()
    call_vol = raw[call_mask].groupby("strike")["vol"].sum()
    put_vol  = raw[put_mask].groupby("strike")["vol"].sum()

    if "notional_delta" in raw.columns:
        # Gross delta notional: |call delta| + |put delta|, mirroring abs_gex.
        nd = raw.groupby("strike")["notional_delta"].sum()
    else:  # provider did not supply delta
        nd = None

    idx = net_gex.index
    df = pd.DataFrame({
        "strike":   idx,
        "net_gex":  net_gex.values,
        "call_gex": call_gex.reindex(idx, fill_value=0).values,
        "put_gex":  put_gex.reindex(idx, fill_value=0).values,
        "call_oi":  call_oi.reindex(idx, fill_value=0).values,
        "put_oi":   put_oi.reindex(idx, fill_value=0).values,
        "call_vol": call_vol.reindex(idx, fill_value=0).values,
        "put_vol":  put_vol.reindex(idx, fill_value=0).values,
    }).sort_values("strike").reset_index(drop=True)
    df["ag"] = df["call_gex"] - df["put_gex"]
    # Absolute gamma exposure = call GEX + |put GEX| (put_gex is stored negative)
    df["abs_gex"] = df["ag"]
    df["notional_delta"] = (
        nd.reindex(df["strike"], fill_value=0).values if nd is not None else 0.0
    )

    logger.info(f"[{symbol}] GEX computed for {len(df)} strikes")
    return df


# ---------------------------------------------------------------------------
# Expirations fetcher (used to populate multi-select in UI)
# ---------------------------------------------------------------------------

def get_expirations(symbol: str, provider: str = "yahoo") -> list:
    """Return list of available expiry date strings for a symbol."""
    cfg = SYMBOL_CONFIG[symbol]
    if provider == "tradier":
        if not TRADIER_TOKEN:
            return []
        tradier_sym = cfg["yf"].lstrip("^")
        try:
            data = _tradier_get("/v1/markets/options/expirations", {"symbol": tradier_sym})
            exps = data.get("expirations", {}).get("date", [])
            if isinstance(exps, str):
                exps = [exps]
            return exps
        except Exception as exc:
            logger.warning(f"Tradier expirations error: {exc}")
            return []
    else:
        # yahoo and ib both use yfinance for chains
        yf_ticker = cfg["yf"]
        try:
            ticker = yf.Ticker(yf_ticker)
            return list(ticker.options)
        except Exception as exc:
            logger.warning(f"yfinance expirations error: {exc}")
            return []


# ═══════════════════════════════════════════════════════════════════════════
# Provider: Yahoo Finance
# ═══════════════════════════════════════════════════════════════════════════

def _yf_spot(ticker_str: str) -> Optional[float]:
    try:
        t = yf.Ticker(ticker_str)
        hist = t.history(period="1d", interval="5m")
        if not hist.empty:
            return float(hist["Close"].iloc[-1])
        info = t.info
        return float(info.get("regularMarketPrice") or info.get("previousClose") or 0) or None
    except Exception as exc:
        logger.warning(f"yfinance spot fallback failed for {ticker_str}: {exc}")
        return None


def fetch_gex_yfinance(
    symbol: str,
    max_expiry_days: int = 45,
    strike_pct: float = 0.12,
    expiry_dates: list = None,
) -> Tuple[pd.DataFrame, float]:
    """Fetch GEX via yfinance. Spot + chain from yfinance, gamma via Black-Scholes."""
    cfg = SYMBOL_CONFIG[symbol]
    multiplier = cfg["multiplier"]
    yf_ticker = cfg["yf"]

    spot = _yf_spot(yf_ticker)
    if spot is None:
        raise ValueError(f"Cannot get spot price for {symbol}")
    logger.info(f"[{symbol}] Spot={spot:.2f} (source: yfinance)")

    ticker = yf.Ticker(yf_ticker)
    all_expirations = ticker.options
    if not all_expirations:
        raise ValueError(f"yfinance returned no option expirations for {yf_ticker}")

    today = date.today()

    if expiry_dates:
        valid_exps = [exp for exp in all_expirations if exp in expiry_dates]
        if not valid_exps:
            raise ValueError(f"None of the selected expiry dates are available for {yf_ticker}")
    else:
        valid_exps = [
            exp for exp in all_expirations
            if 0 < (datetime.strptime(exp, "%Y-%m-%d").date() - today).days <= max_expiry_days
        ]
        if not valid_exps:
            valid_exps = list(all_expirations[:5])
        valid_exps = valid_exps[:10]
    logger.info(f"[{symbol}] Using {len(valid_exps)} expirations: {valid_exps}")

    lo, hi = spot * (1 - strike_pct), spot * (1 + strike_pct)
    rows = []

    for exp_str in valid_exps:
        exp_date = datetime.strptime(exp_str, "%Y-%m-%d").date()
        T = max((exp_date - today).days, 1) / 365.0

        try:
            chain = ticker.option_chain(exp_str)
        except Exception as exc:
            logger.warning(f"yfinance chain error for {exp_str}: {exc}")
            continue

        for right, df_side in (("C", chain.calls), ("P", chain.puts)):
            mask = (df_side["strike"] >= lo) & (df_side["strike"] <= hi)
            side = df_side[mask].copy()

            for _, row in side.iterrows():
                K = float(row["strike"])
                iv_raw = row.get("impliedVolatility", 0)
                oi_raw = row.get("openInterest", 0)
                vol_raw = row.get("volume", 0)
                iv = float(iv_raw) if iv_raw == iv_raw else 0.0
                oi = int(oi_raw) if oi_raw == oi_raw and oi_raw is not None else 0
                vol = int(vol_raw) if vol_raw == vol_raw and vol_raw is not None else 0

                if iv <= 0 or oi <= 0:
                    continue

                gamma = _bs_gamma(spot, K, T, iv)
                if gamma <= 0:
                    continue

                gex = gamma * oi * multiplier * spot ** 2 * 0.01
                if right == "P":
                    gex = -gex

                delta = _bs_delta(spot, K, T, iv, right)

                rows.append({
                    "strike": K, "right": right, "expiry": exp_str,
                    "gamma": gamma, "iv": iv, "oi": oi, "vol": vol, "gex": gex,
                    "delta": delta,
                    "notional_delta": abs(delta) * oi * multiplier * spot,
                })

    if not rows:
        raise ValueError(f"No valid GEX rows for {symbol} via yfinance")

    return _aggregate_gex(rows, symbol), spot


# ═══════════════════════════════════════════════════════════════════════════
# Provider: Tradier
# ═══════════════════════════════════════════════════════════════════════════

TRADIER_TOKEN = os.environ.get("TRADIER_TOKEN", "")
TRADIER_BASE  = os.environ.get("TRADIER_BASE", "https://api.tradier.com")


def _tradier_headers():
    return {
        "Authorization": f"Bearer {TRADIER_TOKEN}",
        "Accept": "application/json",
    }


def _tradier_get(path: str, params: dict) -> dict:
    """Make a GET request to Tradier API."""
    url = f"{TRADIER_BASE}{path}"
    r = requests.get(url, headers=_tradier_headers(), params=params, timeout=15)
    r.raise_for_status()
    return r.json()


def _tradier_spot(symbol: str) -> Optional[float]:
    """Fetch spot price from Tradier quotes endpoint."""
    try:
        data = _tradier_get("/v1/markets/quotes", {"symbols": symbol})
        quotes = data.get("quotes", {})
        quote = quotes.get("quote", {})
        if isinstance(quote, list):
            quote = quote[0]
        return float(quote.get("last") or quote.get("close") or 0) or None
    except Exception as exc:
        logger.warning(f"Tradier spot failed for {symbol}: {exc}")
        return None


def fetch_gex_tradier(
    symbol: str,
    max_expiry_days: int = 45,
    strike_pct: float = 0.12,
    expiry_dates: list = None,
) -> Tuple[pd.DataFrame, float]:
    """Fetch GEX via Tradier API. Uses Tradier greeks (gamma from ORATS)."""
    if not TRADIER_TOKEN:
        raise ValueError(
            "TRADIER_TOKEN not set. Export it as an environment variable or "
            "add it to a .env file. Get your token at https://web.tradier.com/user/api"
        )

    cfg = SYMBOL_CONFIG[symbol]
    multiplier = cfg["multiplier"]
    # Tradier uses plain ticker (SPY, not ^SPX); SPX needs special handling
    tradier_sym = cfg["yf"].lstrip("^")

    spot = _tradier_spot(tradier_sym)
    if spot is None:
        raise ValueError(f"Cannot get spot price for {symbol} via Tradier")
    logger.info(f"[{symbol}] Spot={spot:.2f} (source: Tradier)")

    # Get expirations
    exp_data = _tradier_get("/v1/markets/options/expirations", {"symbol": tradier_sym})
    expirations = exp_data.get("expirations", {}).get("date", [])
    if isinstance(expirations, str):
        expirations = [expirations]
    if not expirations:
        raise ValueError(f"Tradier returned no expirations for {tradier_sym}")

    today = date.today()

    if expiry_dates:
        valid_exps = [exp for exp in expirations if exp in expiry_dates]
        if not valid_exps:
            raise ValueError(f"None of the selected expiry dates are available for {tradier_sym} via Tradier")
    else:
        valid_exps = [
            exp for exp in expirations
            if 0 < (datetime.strptime(exp, "%Y-%m-%d").date() - today).days <= max_expiry_days
        ]
        if not valid_exps:
            valid_exps = expirations[:5]
        valid_exps = valid_exps[:10]
    logger.info(f"[{symbol}] Using {len(valid_exps)} expirations via Tradier")

    lo, hi = spot * (1 - strike_pct), spot * (1 + strike_pct)
    rows = []

    for exp_str in valid_exps:
        exp_date = datetime.strptime(exp_str, "%Y-%m-%d").date()
        T = max((exp_date - today).days, 1) / 365.0

        try:
            chain_data = _tradier_get("/v1/markets/options/chains", {
                "symbol": tradier_sym,
                "expiration": exp_str,
                "greeks": "true",
            })
        except Exception as exc:
            logger.warning(f"Tradier chain error for {exp_str}: {exc}")
            continue

        options = chain_data.get("options", {}).get("option", [])
        if not options:
            continue

        for opt in options:
            K = float(opt.get("strike", 0))
            if K < lo or K > hi:
                continue

            oi = int(opt.get("open_interest", 0) or 0)
            vol = int(opt.get("volume", 0) or 0)
            right = "C" if opt.get("option_type") == "call" else "P"

            greeks = opt.get("greeks") or {}
            gamma = float(greeks.get("gamma", 0) or 0)
            iv = float(greeks.get("mid_iv", 0) or 0)

            # If Tradier didn't return gamma, compute locally
            if gamma <= 0 and iv > 0:
                gamma = _bs_gamma(spot, K, T, iv)

            if gamma <= 0 or oi <= 0:
                continue

            gex = gamma * oi * multiplier * spot ** 2 * 0.01
            if right == "P":
                gex = -gex

            delta = float(greeks.get("delta", 0) or 0)
            if delta == 0 and iv > 0:
                delta = _bs_delta(spot, K, T, iv, right)

            rows.append({
                "strike": K, "right": right, "expiry": exp_str,
                "gamma": gamma, "iv": iv, "oi": oi, "vol": vol, "gex": gex,
                "delta": delta,
                "notional_delta": abs(delta) * oi * multiplier * spot,
            })

    if not rows:
        raise ValueError(f"No valid GEX rows for {symbol} via Tradier")

    return _aggregate_gex(rows, symbol), spot


# ═══════════════════════════════════════════════════════════════════════════
# Provider: Interactive Brokers (spot via IB, chain via yfinance)
# ═══════════════════════════════════════════════════════════════════════════

def _make_underlying(symbol: str):
    cfg = SYMBOL_CONFIG[symbol]
    if cfg["sec_type"] == "IND":
        return Index(symbol, cfg["exchange"], cfg["currency"])
    return Stock(symbol, cfg["exchange"], cfg["currency"])


class IBClient:
    """Manages a single IB TWS connection, used only for live spot price."""

    def __init__(self, host: str = "127.0.0.1", port: int = 7496, client_id: int = 10):
        self.host = host
        self.port = port
        self.client_id = client_id
        self._ib = IB()

    @property
    def connected(self) -> bool:
        return self._ib.isConnected()

    def connect(self) -> Tuple[bool, str]:
        if self._ib.isConnected():
            return True, "Already connected"
        try:
            self._ib.connect(
                self.host, self.port,
                clientId=self.client_id,
                readonly=True,
                timeout=10,
            )
            accts = self._ib.managedAccounts()
            return True, f"Connected — account(s): {', '.join(accts)}"
        except Exception as exc:
            return False, str(exc)

    def disconnect(self):
        try:
            self._ib.disconnect()
        except Exception:
            pass

    def get_spot_ib(self, symbol: str) -> Optional[float]:
        try:
            underlying = _make_underlying(symbol)
            self._ib.qualifyContracts(underlying)
            bars = self._ib.reqHistoricalData(
                underlying, endDateTime="", durationStr="1 D",
                barSizeSetting="5 mins", whatToShow="TRADES",
                useRTH=False, keepUpToDate=False,
            )
            if bars:
                return float(bars[-1].close)
        except Exception as exc:
            logger.warning(f"IB spot fetch failed for {symbol}: {exc}")
        return None

    def fetch_gex(
        self,
        symbol: str,
        max_expiry_days: int = 45,
        strike_pct: float = 0.12,
        expiry_dates: list = None,
    ) -> Tuple[pd.DataFrame, float]:
        """IB spot (when connected) + yfinance chain."""
        cfg = SYMBOL_CONFIG[symbol]
        yf_ticker = cfg["yf"]

        # Try IB spot first if connected, fall back to yfinance
        spot = None
        if self.connected:
            spot = self.get_spot_ib(symbol)
            if spot:
                logger.info(f"[{symbol}] Spot={spot:.2f} (source: IB)")

        if spot is None:
            spot = _yf_spot(yf_ticker)
            if spot is None:
                raise ValueError(f"Cannot get spot price for {symbol}")
            logger.info(f"[{symbol}] Spot={spot:.2f} (source: yfinance fallback)")

        # Chain always from yfinance (IB requires market data subscription)
        df, _yf_spot_unused = fetch_gex_yfinance(symbol, max_expiry_days, strike_pct, expiry_dates=expiry_dates)
        return df, spot


# ═══════════════════════════════════════════════════════════════════════════
# Unified fetch dispatcher
# ═══════════════════════════════════════════════════════════════════════════

def fetch_gex(
    symbol: str,
    provider: str = "yahoo",
    max_expiry_days: int = 45,
    strike_pct: float = 0.12,
    ib_client: Optional[IBClient] = None,
    expiry_dates: list = None,
) -> Tuple[pd.DataFrame, float]:
    """Fetch GEX data using the specified provider.

    provider: "yahoo", "tradier", or "ib"
    """
    if provider == "tradier":
        return fetch_gex_tradier(symbol, max_expiry_days, strike_pct, expiry_dates=expiry_dates)
    elif provider == "ib":
        if ib_client is None:
            raise ValueError("IB provider requires a connected IBClient")
        return ib_client.fetch_gex(symbol, max_expiry_days, strike_pct, expiry_dates=expiry_dates)
    else:
        return fetch_gex_yfinance(symbol, max_expiry_days, strike_pct, expiry_dates=expiry_dates)


# ---------------------------------------------------------------------------
# Key levels
# ---------------------------------------------------------------------------

def compute_key_levels(df: pd.DataFrame, spot: float) -> dict:
    """Derive key GEX levels from the strike/GEX DataFrame."""
    if df.empty:
        return {}

    sorted_df = df.sort_values("strike")
    gex_vals = sorted_df["net_gex"].values
    strikes = sorted_df["strike"].values

    # Gamma flip = where per-strike net GEX crosses zero (nearest to spot)
    gamma_flip = None
    best_dist = float("inf")
    for i in range(1, len(gex_vals)):
        if gex_vals[i - 1] * gex_vals[i] < 0:
            # Linear interpolation between the two strikes
            flip = float(
                strikes[i - 1]
                + (strikes[i] - strikes[i - 1]) * (-gex_vals[i - 1]) / (gex_vals[i] - gex_vals[i - 1])
            )
            dist = abs(flip - spot)
            if dist < best_dist:
                best_dist = dist
                gamma_flip = flip

    call_wall_idx = df["call_gex"].idxmax()
    put_wall_idx  = df["put_gex"].idxmin()

    return {
        "total_gex":  float(df["net_gex"].sum()),
        "gamma_flip": gamma_flip,
        "call_wall":  float(df.loc[call_wall_idx, "strike"]) if call_wall_idx is not None else None,
        "put_wall":   float(df.loc[put_wall_idx,  "strike"]) if put_wall_idx  is not None else None,
    }
