"""
Data layer for GEX Dashboard — multiple provider support.

Providers:
  - Yahoo Finance:  yfinance (free, no account needed)
  - Alpaca:         REST API — the only provider here with index options
                    (SPX/VIX/XSP) *and* real open interest; requires API keys
  - Tradier:        REST API (free sandbox, paid production — requires API token)
  - IB TWS:         Interactive Brokers (spot price only, options via yfinance)

Gamma is always computed locally via Black-Scholes when the provider
does not supply it directly (yfinance, IB). Tradier returns greeks
from ORATS, so we use those directly.
"""

import logging
import math
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta
from typing import Optional, Tuple

import numpy as np
import pandas as pd
import requests


# ---------------------------------------------------------------------------
# .env loading
#
# Credentials live in a gitignored .env next to this module so they are not
# passed on the command line or baked into the source. Real environment
# variables always win, so a shell export can override the file.
# ---------------------------------------------------------------------------

def _load_dotenv(path: str = None) -> None:
    path = path or os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env")
    if not os.path.exists(path):
        return
    try:
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                key, _, val = line.partition("=")
                key, val = key.strip(), val.strip().strip('"').strip("'")
                if key and key not in os.environ:
                    os.environ[key] = val
    except Exception as exc:            # never let config reading kill startup
        logging.getLogger(__name__).warning(f".env not loaded: {exc}")


_load_dotenv()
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


def _bs_price(S: float, K: float, T: float, sigma: float, right: str,
              r: float = RISK_FREE_RATE) -> float:
    """Black-Scholes price. SPX/index options are European, so this is exact."""
    if T <= 0 or sigma <= 0 or S <= 0 or K <= 0:
        return 0.0
    d1 = (math.log(S / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * math.sqrt(T))
    d2 = d1 - sigma * math.sqrt(T)
    disc = math.exp(-r * T)
    if right == "C":
        return S * norm.cdf(d1) - K * disc * norm.cdf(d2)
    return K * disc * norm.cdf(-d2) - S * norm.cdf(-d1)


def _implied_vol(price: float, S: float, K: float, T: float, right: str,
                 r: float = RISK_FREE_RATE) -> float:
    """Invert Black-Scholes for sigma via bisection. 0.0 when not solvable.

    Needed for providers that return quotes but no greeks — Alpaca's free
    ``indicative`` feed omits greeks and IV entirely (they require the OPRA
    subscription), so gamma has to be derived from the market price.
    """
    if price <= 0 or T <= 0 or S <= 0 or K <= 0:
        return 0.0
    # No-arbitrage bounds: outside them there is no sigma that fits.
    intrinsic = max(0.0, (S - K * math.exp(-r * T)) if right == "C"
                    else (K * math.exp(-r * T) - S))
    if price < intrinsic - 1e-6 or price >= S * 1.5:
        return 0.0

    lo, hi = 1e-4, 5.0
    try:
        if _bs_price(S, K, T, hi, right, r) < price:
            return 0.0                       # beyond 500% vol; treat as bad quote
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            if _bs_price(S, K, T, mid, right, r) < price:
                lo = mid
            else:
                hi = mid
            if hi - lo < 1e-6:
                break
    except (ValueError, OverflowError):
        return 0.0
    sigma = 0.5 * (lo + hi)
    return sigma if 1e-3 < sigma < 4.99 else 0.0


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

def get_expirations(symbol: str, provider: str = "yahoo",
                    force_refresh: bool = False) -> list:
    """Return list of available expiry date strings for a symbol."""
    key = (provider or "yahoo", symbol)
    if not force_refresh and EXPIRY_CACHE_TTL > 0:
        with _cache_lock:
            hit = _expiry_cache.get(key)
        if hit is not None and (time.time() - hit[0]) < EXPIRY_CACHE_TTL:
            return list(hit[1])

    exps = _get_expirations_uncached(symbol, provider)
    if EXPIRY_CACHE_TTL > 0 and exps:
        with _cache_lock:
            _expiry_cache[key] = (time.time(), list(exps))
    return exps


def _get_expirations_uncached(symbol: str, provider: str = "yahoo") -> list:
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
    n_contracts = n_no_oi = n_no_iv = 0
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

                n_contracts += 1
                if oi <= 0:
                    n_no_oi += 1
                if iv <= 0:
                    n_no_iv += 1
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

    # Fail loudly when the feed has essentially no open interest. A handful of
    # stray non-zero-OI contracts would otherwise produce a chart and "key
    # levels" derived from noise, which looks authoritative and is meaningless.
    # Yahoo publishes no open interest for index options (SPX, NDX, RUT ...),
    # and GEX is gamma x OI, so nothing can be computed from that feed.
    if n_contracts and n_no_oi >= 0.95 * n_contracts:
        raise ValueError(
            f"Yahoo Finance reports no open interest for {symbol} "
            f"({n_no_oi}/{n_contracts} contracts have OI = 0), and GEX is "
            f"gamma x open interest. This is a limitation of the Yahoo feed for "
            f"index options, not a bad expiry selection - switch Provider to "
            f"Tradier (needs TRADIER_TOKEN) or IB TWS for {symbol}, or use an "
            f"ETF proxy such as SPY."
        )

    if not rows:
        raise ValueError(
            f"No valid GEX rows for {symbol} via yfinance "
            f"({n_contracts} contracts scanned; {n_no_oi} had no open interest, "
            f"{n_no_iv} had no implied volatility)"
        )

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

# ═══════════════════════════════════════════════════════════════════════════
# Provider: Alpaca
#
# Alpaca is the only provider here that covers *index* options (SPX, SPXW, VIX,
# XSP, DJX) with real open interest, which Yahoo does not publish at all.
#
# It splits the data we need across two APIs:
#   - Trading  /v2/options/contracts        -> strike, type, expiry, OPEN INTEREST
#   - Data     /v1beta1/options/snapshots   -> greeks (gamma, delta), IV, volume
# so a chain is assembled by joining the two on the OCC contract symbol.
#
# Spot comes from yfinance, as it does for the IB provider: Alpaca's equity
# quote API does not cover cash indices, and Yahoo's *spot* for ^SPX is fine —
# it is only Yahoo's open interest that is unusable for indices.
# ═══════════════════════════════════════════════════════════════════════════

ALPACA_API_KEY = os.environ.get("ALPACA_API_KEY") or os.environ.get("APCA_API_KEY_ID", "")
ALPACA_SECRET_KEY = os.environ.get("ALPACA_SECRET_KEY") or os.environ.get("APCA_API_SECRET_KEY", "")
# Contracts (with open interest) are served by the trading API; paper works too.
ALPACA_TRADING_BASE = os.environ.get(
    "ALPACA_TRADING_BASE",
    "https://paper-api.alpaca.markets" if os.environ.get("ALPACA_PAPER") else "https://api.alpaca.markets",
)
ALPACA_DATA_BASE = os.environ.get("ALPACA_DATA_BASE", "https://data.alpaca.markets")
# "opra" needs a paid subscription; "indicative" is the free fallback.
ALPACA_FEED = os.environ.get("ALPACA_FEED", "")

_ALPACA_SNAPSHOT_CHUNK = 100   # documented cap on ?symbols=
# Concurrency for chain assembly. Alpaca's free tier allows 200 req/min, so 8
# in flight stays well inside the budget while cutting wall-clock ~5x.
_ALPACA_MAX_WORKERS = int(os.environ.get("ALPACA_MAX_WORKERS", "8"))


def _alpaca_headers() -> dict:
    return {
        "APCA-API-KEY-ID": ALPACA_API_KEY,
        "APCA-API-SECRET-KEY": ALPACA_SECRET_KEY,
        "accept": "application/json",
    }


def _alpaca_get(base: str, path: str, params: dict) -> dict:
    resp = requests.get(f"{base}{path}", headers=_alpaca_headers(),
                        params=params, timeout=30)
    if resp.status_code == 401:
        raise ValueError(
            "Alpaca rejected the credentials (401). Check ALPACA_API_KEY / "
            "ALPACA_SECRET_KEY, and that they match the environment selected by "
            "ALPACA_PAPER."
        )
    if resp.status_code == 403:
        detail = ""
        try:
            detail = (resp.json() or {}).get("message", "")
        except Exception:
            pass
        if "OPRA" in detail:
            raise ValueError(
                "Alpaca: the OPRA agreement is not signed on this account, so "
                "real-time options data (and greeks) is unavailable. The free "
                "indicative feed is used instead and implied volatility is "
                "solved from quotes."
            )
        raise ValueError(
            f"Alpaca returned 403 for {path}"
            f"{': ' + detail if detail else ''}. Options data or index options "
            f"may not be enabled on this account."
        )
    resp.raise_for_status()
    return resp.json()


def _alpaca_contracts(underlying: str, exp_str: str, lo: float, hi: float) -> list:
    """Every active contract for one expiry inside the strike window.

    This is the only Alpaca endpoint that carries open interest.
    """
    out, page_token = [], None
    while True:
        params = {
            "underlying_symbols": underlying,
            "expiration_date": exp_str,
            "strike_price_gte": f"{lo:.2f}",
            "strike_price_lte": f"{hi:.2f}",
            "status": "active",
            "limit": 10000,
        }
        if page_token:
            params["page_token"] = page_token
        data = _alpaca_get(ALPACA_TRADING_BASE, "/v2/options/contracts", params)
        out.extend(data.get("option_contracts") or [])
        page_token = data.get("next_page_token")
        if not page_token:
            return out


def _alpaca_snapshot_batch(chunk: list) -> dict:
    """One batch of <=100 contract symbols."""
    out = {}
    params = {"symbols": ",".join(chunk), "limit": 1000}
    if ALPACA_FEED:
        params["feed"] = ALPACA_FEED
    page_token = None
    while True:
        if page_token:
            params["page_token"] = page_token
        try:
            data = _alpaca_get(ALPACA_DATA_BASE, "/v1beta1/options/snapshots", params)
        except Exception as exc:
            # Greeks are recoverable (IV is solved from price below); open
            # interest is not, so a snapshot failure degrades the fetch rather
            # than killing it.
            logger.warning(f"Alpaca snapshot batch failed: {exc}")
            break
        out.update(data.get("snapshots") or {})
        page_token = data.get("next_page_token")
        if not page_token:
            break
    return out


def _alpaca_snapshots(symbols: list) -> dict:
    """greeks + IV + volume, keyed by contract symbol.

    Batched at the documented 100-symbol cap and fetched concurrently — a wide
    strike window over several expiries is dozens of round trips, and doing
    them in series is what made the dashboard look hung.
    """
    chunks = [symbols[i:i + _ALPACA_SNAPSHOT_CHUNK]
              for i in range(0, len(symbols), _ALPACA_SNAPSHOT_CHUNK)]
    if not chunks:
        return {}
    snaps = {}
    with ThreadPoolExecutor(max_workers=min(_ALPACA_MAX_WORKERS, len(chunks))) as pool:
        for part in pool.map(_alpaca_snapshot_batch, chunks):
            snaps.update(part)
    return snaps


def fetch_gex_alpaca(
    symbol: str,
    max_expiry_days: int = 45,
    strike_pct: float = 0.12,
    expiry_dates: list = None,
) -> Tuple[pd.DataFrame, float]:
    """Fetch GEX via Alpaca. Contracts+OI from the trading API, greeks from data."""
    if not (ALPACA_API_KEY and ALPACA_SECRET_KEY):
        raise ValueError(
            "Alpaca provider needs credentials: set ALPACA_API_KEY and "
            "ALPACA_SECRET_KEY (or APCA_API_KEY_ID / APCA_API_SECRET_KEY), then "
            "restart. Set ALPACA_PAPER=1 to use the paper endpoint."
        )

    cfg = SYMBOL_CONFIG[symbol]
    underlying = cfg["yf"].lstrip("^")          # ^SPX -> SPX

    spot = _yf_spot(cfg["yf"])
    if spot is None:
        raise ValueError(f"Cannot get spot price for {symbol}")
    logger.info(f"[{symbol}] Spot={spot:.2f} (source: yfinance; chain: Alpaca)")

    if expiry_dates:
        valid_exps = list(expiry_dates)
    else:
        today = date.today()
        valid_exps = [
            e for e in get_expirations(symbol, provider="yahoo")
            if 0 <= (datetime.strptime(e, "%Y-%m-%d").date() - today).days <= max_expiry_days
        ]
    if not valid_exps:
        raise ValueError(f"No expirations selected for {symbol}")

    lo, hi = spot * (1 - strike_pct), spot * (1 + strike_pct)
    today = date.today()

    def _one(exp_str):
        try:
            return _alpaca_contracts(underlying, exp_str, lo, hi)
        except Exception as exc:
            logger.warning(f"Alpaca contracts error for {exp_str}: {exc}")
            return []

    contracts = []
    with ThreadPoolExecutor(max_workers=min(_ALPACA_MAX_WORKERS,
                                            len(valid_exps))) as pool:
        for part in pool.map(_one, valid_exps):
            contracts.extend(part)
    if not contracts:
        raise ValueError(
            f"Alpaca returned no option contracts for {underlying} in "
            f"{valid_exps[0]}..{valid_exps[-1]} within {strike_pct:.0%} of spot. "
            f"Index options require them to be enabled on the account."
        )

    # Only contracts with open interest can contribute to GEX (gamma x OI), so
    # do not spend round trips fetching greeks for the rest.
    live = [c for c in contracts if int(float(c.get("open_interest") or 0)) > 0]
    logger.info(f"[{symbol}] Alpaca: {len(live)}/{len(contracts)} contracts have OI; "
                f"fetching greeks for those only")
    snaps = _alpaca_snapshots([c["symbol"] for c in live])

    rows = []
    n_contracts = n_no_oi = n_no_gamma = n_iv_solved = 0
    for c in contracts:
        try:
            K = float(c["strike_price"])
        except (TypeError, ValueError):
            continue
        oi = int(float(c.get("open_interest") or 0))
        multiplier = float(c.get("multiplier") or cfg["multiplier"])
        right = "C" if str(c.get("type", "")).lower().startswith("c") else "P"
        exp_str = c["expiration_date"]
        T = max((datetime.strptime(exp_str, "%Y-%m-%d").date() - today).days, 1) / 365.0

        n_contracts += 1
        if oi <= 0:
            n_no_oi += 1
            continue

        snap = snaps.get(c["symbol"]) or {}
        greeks = snap.get("greeks") or {}
        iv = float(snap.get("impliedVolatility") or 0)
        gamma = float(greeks.get("gamma") or 0)
        delta = float(greeks.get("delta") or 0)

        # The free "indicative" feed returns quotes but no greeks and no IV
        # (those need the OPRA subscription), so back IV out of the price.
        if iv <= 0:
            q = snap.get("latestQuote") or {}
            bid, ask = float(q.get("bp") or 0), float(q.get("ap") or 0)
            if bid > 0 and ask > 0:
                px = 0.5 * (bid + ask)
            else:
                px = float((snap.get("latestTrade") or {}).get("p") or 0) or \
                     float((snap.get("dailyBar") or {}).get("c") or 0)
            if px > 0:
                iv = _implied_vol(px, spot, K, T, right)
                n_iv_solved += 1

        if gamma <= 0 and iv > 0:
            gamma = _bs_gamma(spot, K, T, iv)
        if delta == 0 and iv > 0:
            delta = _bs_delta(spot, K, T, iv, right)
        if gamma <= 0:
            n_no_gamma += 1
            continue

        vol = int((snap.get("dailyBar") or {}).get("v") or 0)

        gex = gamma * oi * multiplier * spot ** 2 * 0.01
        if right == "P":
            gex = -gex

        rows.append({
            "strike": K, "right": right, "expiry": exp_str,
            "gamma": gamma, "iv": iv, "oi": oi, "vol": vol, "gex": gex,
            "delta": delta,
            "notional_delta": abs(delta) * oi * multiplier * spot,
        })

    if not rows:
        raise ValueError(
            f"No valid GEX rows for {symbol} via Alpaca ({n_contracts} contracts "
            f"scanned; {n_no_oi} had no open interest, {n_no_gamma} yielded no "
            f"gamma). Gamma needs either greeks (OPRA subscription) or a usable "
            f"quote to back implied volatility out of."
        )

    logger.info(f"[{symbol}] Alpaca: {len(rows)} usable of {n_contracts} contracts "
                f"({n_no_oi} no OI, {n_no_gamma} no gamma, {n_iv_solved} IV solved "
                f"from price)")
    return _aggregate_gex(rows, symbol), spot


# ---------------------------------------------------------------------------
# Provider capabilities
#
# Yahoo publishes no open interest for *index* options (SPX/NDX/RUT), and GEX is
# gamma x open interest, so those pairings cannot work at all. Expose that as
# data so the UI can grey the combination out instead of letting the user pick
# it and then get an error.
# ---------------------------------------------------------------------------

PROVIDER_INFO = {
    "yahoo":   {"label": "Yahoo Finance", "index_ok": False, "needs": ""},
    "alpaca":  {"label": "Alpaca",        "index_ok": True,
                "needs": "ALPACA_API_KEY + ALPACA_SECRET_KEY"},
    "tradier": {"label": "Tradier",       "index_ok": True, "needs": "TRADIER_TOKEN"},
    "ib":      {"label": "IB TWS",        "index_ok": True, "needs": ""},
}


def is_index_symbol(symbol: str) -> bool:
    return SYMBOL_CONFIG.get(symbol, {}).get("sec_type") == "IND"


def provider_ready(provider: str) -> bool:
    """False when the provider is configured but missing its credentials."""
    if provider == "alpaca":
        return bool(ALPACA_API_KEY and ALPACA_SECRET_KEY)
    if provider == "tradier":
        return bool(TRADIER_TOKEN)
    return True


def symbol_supported(symbol: str, provider: str) -> bool:
    info = PROVIDER_INFO.get(provider or "yahoo", PROVIDER_INFO["yahoo"])
    return bool(info["index_ok"]) or not is_index_symbol(symbol)


def unsupported_reason(symbol: str, provider: str) -> str:
    info = PROVIDER_INFO.get(provider or "yahoo", PROVIDER_INFO["yahoo"])
    if not symbol_supported(symbol, provider):
        return f"{info['label']} has no open interest for index options"
    return ""


# ---------------------------------------------------------------------------
# Chain cache
#
# Option chains are re-fetched on every symbol / strike-range / expiry change,
# which is the bulk of the wall-clock cost (~0.1s per expiry). Cache the
# assembled per-strike frame so flipping presets or symbols is instant, and let
# the caller force a refetch (the Refresh button).
#
# Open interest only updates once a day (OCC publishes overnight), so a few
# minutes of staleness costs nothing for GEX. GEX_CACHE_TTL=0 disables caching.
# ---------------------------------------------------------------------------

CHAIN_CACHE_TTL = float(os.environ.get("GEX_CACHE_TTL", "300"))
EXPIRY_CACHE_TTL = float(os.environ.get("GEX_EXPIRY_CACHE_TTL", "900"))

_chain_cache: dict = {}
_expiry_cache: dict = {}
_cache_lock = threading.Lock()


def _chain_key(symbol, provider, strike_pct, expiry_dates):
    return (provider or "yahoo", symbol, round(float(strike_pct or 0), 6),
            tuple(sorted(expiry_dates or [])))


def cache_clear() -> None:
    """Drop every cached chain and expiry list."""
    with _cache_lock:
        _chain_cache.clear()
        _expiry_cache.clear()
    logger.info("cache cleared")


def cache_stats() -> dict:
    with _cache_lock:
        return {"chains": len(_chain_cache), "expiries": len(_expiry_cache),
                "ttl": CHAIN_CACHE_TTL}


def fetch_gex(
    symbol: str,
    provider: str = "yahoo",
    max_expiry_days: int = 45,
    strike_pct: float = 0.12,
    ib_client: Optional[IBClient] = None,
    expiry_dates: list = None,
    force_refresh: bool = False,
    return_meta: bool = False,
):
    """Fetch GEX data using the specified provider.

    provider: "yahoo", "alpaca", "tradier", or "ib"

    Results are cached for ``CHAIN_CACHE_TTL`` seconds; ``force_refresh``
    bypasses (and replaces) the cached entry. With ``return_meta`` the call
    returns ``(df, spot, meta)`` where meta describes cache age.
    """
    key = _chain_key(symbol, provider, strike_pct, expiry_dates)
    now = time.time()

    if not force_refresh and CHAIN_CACHE_TTL > 0:
        with _cache_lock:
            hit = _chain_cache.get(key)
        if hit is not None:
            ts, df, spot = hit
            age = now - ts
            if age < CHAIN_CACHE_TTL:
                logger.info(f"[{symbol}] chain cache HIT (age {age:.0f}s)")
                meta = {"cached": True, "age_s": age, "fetched_at": ts}
                return (df.copy(), spot, meta) if return_meta else (df.copy(), spot)

    if provider == "alpaca":
        df, spot = fetch_gex_alpaca(symbol, max_expiry_days, strike_pct,
                                    expiry_dates=expiry_dates)
    elif provider == "tradier":
        df, spot = fetch_gex_tradier(symbol, max_expiry_days, strike_pct,
                                     expiry_dates=expiry_dates)
    elif provider == "ib":
        if ib_client is None:
            raise ValueError("IB provider requires a connected IBClient")
        df, spot = ib_client.fetch_gex(symbol, max_expiry_days, strike_pct,
                                       expiry_dates=expiry_dates)
    else:
        df, spot = fetch_gex_yfinance(symbol, max_expiry_days, strike_pct,
                                      expiry_dates=expiry_dates)

    if CHAIN_CACHE_TTL > 0:
        with _cache_lock:
            _chain_cache[key] = (time.time(), df.copy(), spot)

    meta = {"cached": False, "age_s": 0.0, "fetched_at": time.time()}
    return (df, spot, meta) if return_meta else (df, spot)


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
