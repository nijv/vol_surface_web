"""CBOE delayed-quotes provider (free, ~15 min delayed, full chain with bid/ask).

Endpoint: https://cdn.cboe.com/api/global/delayed_quotes/options/{symbol}.json
Index symbols are prefixed with an underscore (``_SPX``, ``_NDX``, ``_RUT``, ``_VIX``);
ETFs / equities are not (``SPY``, ``QQQ``, ``AAPL``).

Why CBOE rather than Yahoo as the default free source: it publishes genuine
consolidated bid/ask for *every* listed strike together with a snapshot timestamp,
including SPX weeklies/dailies, whereas Yahoo's chain frequently shows zero or stale
bid/ask outside regular hours and has no reliable snapshot time.
"""
from __future__ import annotations

import json
import logging
import re
import time
import urllib.parse
import urllib.request

import numpy as np
import pandas as pd

from .base import OptionChainProvider, exercise_style, parse_occ_symbol, settlement_style
from .schema import OptionChain

log = logging.getLogger(__name__)

CBOE_URL = "https://cdn.cboe.com/api/global/delayed_quotes/options/{symbol}.json"
CBOE_INDICES = {"SPX", "XSP", "NDX", "RUT", "VIX", "DJX", "OEX", "XEO", "MRUT", "XND"}
# Tickers are user input: only letters, digits, '.' and '-' (BRK.B, BF-B), at most 12 chars,
# so a ticker can never change the request path or a file name built from it.
TICKER_RE = re.compile(r"[A-Z0-9][A-Z0-9.\-]{0,11}")
MAX_RESPONSE_BYTES = 64 * 1024 * 1024  # a full SPX chain is ~20 MB


def validate_ticker(ticker: str) -> str:
    """Upper-cased ticker without a leading ^ or _, or ValueError if it is not a plain symbol."""
    t = str(ticker).strip().upper().lstrip("^_")
    if not TICKER_RE.fullmatch(t):
        raise ValueError(f"invalid ticker {ticker!r}")
    return t


class CboeProvider(OptionChainProvider):
    name = "cboe"

    def __init__(self, timeout: float = 30.0, retries: int = 3, roots: set[str] | None = None):
        self.timeout = timeout
        self.retries = retries
        self.roots = roots  # optionally restrict to roots, e.g. {"SPXW"} for PM-settled only

    def cboe_symbol(self, ticker: str) -> str:
        t = validate_ticker(ticker)
        return f"_{t}" if t in CBOE_INDICES else t

    def url(self, ticker: str) -> str:
        return CBOE_URL.format(symbol=urllib.parse.quote(self.cboe_symbol(ticker), safe="_.-"))

    def _download(self, url: str) -> dict:
        last_err = None
        for attempt in range(self.retries):
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 volsurf"})
                with urllib.request.urlopen(req, timeout=self.timeout) as r:
                    body = r.read(MAX_RESPONSE_BYTES + 1)
                if len(body) > MAX_RESPONSE_BYTES:
                    raise ValueError(f"response larger than {MAX_RESPONSE_BYTES} bytes")
                return json.loads(body.decode())
            except Exception as e:  # noqa: BLE001 - network errors of all kinds
                last_err = e
                log.warning("CBOE download failed (attempt %d): %s", attempt + 1, e)
                if attempt + 1 < self.retries:
                    time.sleep(2**attempt)
        raise ConnectionError(f"could not download {url}: {last_err}")

    def fetch(self, ticker: str) -> OptionChain:
        return self.parse(self._download(self.url(ticker)), ticker)

    def parse(self, payload: dict, ticker: str) -> OptionChain:
        ticker = validate_ticker(ticker)
        try:
            data = payload["data"]
            spot = float(data.get("current_price") or data.get("close"))
            options = list(data["options"])
        except (AttributeError, KeyError, TypeError, ValueError) as e:
            raise ValueError(f"malformed CBOE payload for {ticker}: {e!r}") from None
        # The payload ``timestamp`` is UTC (an SPX file fetched at 11:04 ET carries 15:05:11 and
        # a last trade at 10:50 ET). Reading it as New York time makes every T 4-5 hours short,
        # which on a next-day expiry moves the ATM vol by almost a vol point.
        if payload.get("timestamp"):
            ts = pd.Timestamp(payload["timestamp"])
            ts = (ts.tz_localize("UTC") if ts.tzinfo is None else ts).tz_convert("America/New_York")
        else:  # last_trade_time is New York local time
            ts = pd.Timestamp(data.get("last_trade_time"))
            if ts.tzinfo is None:
                ts = ts.tz_localize("America/New_York")
        rows = []
        for o in options:
            meta = parse_occ_symbol(str(o.get("option", ""))) if isinstance(o, dict) else None
            if meta is None:
                continue
            if self.roots and meta["root"] not in self.roots:
                continue
            rows.append({
                **meta,
                "bid": o.get("bid"),
                "ask": o.get("ask"),
                "bid_size": o.get("bid_size"),
                "ask_size": o.get("ask_size"),
                "last": o.get("last_trade_price"),
                "volume": o.get("volume"),
                "open_interest": o.get("open_interest"),
                "last_trade_time": o.get("last_trade_time"),
                "vendor_iv": o.get("iv"),
                "settlement": settlement_style(meta["root"]),
                "exercise": exercise_style(meta["root"]),
            })
        quotes = pd.DataFrame(rows)
        if quotes.empty:
            raise ValueError(f"CBOE returned no parsable options for {ticker}")
        quotes["last_trade_time"] = pd.to_datetime(quotes["last_trade_time"], errors="coerce")
        quotes["vendor_iv"] = pd.to_numeric(quotes["vendor_iv"], errors="coerce").replace(0, np.nan)
        return OptionChain(
            underlying=ticker,
            spot=spot,
            valuation_time=ts,
            quotes=quotes,
            source=self.name,
            metadata={"symbol": data.get("symbol")},
        )
