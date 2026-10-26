"""Canonical option-chain contract shared by every data provider.

Every provider (free sources today, MenthorQ vendor feeds tomorrow) must produce an
:class:`OptionChain`. Everything downstream (cleaning, forwards, calibration) only ever
sees this schema, so plugging in a new vendor means writing one adapter and nothing else.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

REQUIRED_COLUMNS = ["expiry", "strike", "option_type", "bid", "ask"]
OPTIONAL_COLUMNS = {
    "last": np.nan,
    "volume": np.nan,
    "open_interest": np.nan,
    "bid_size": np.nan,
    "ask_size": np.nan,
    "last_trade_time": pd.NaT,
    "root": "",
    "settlement": "PM",  # "AM" (open-settled, e.g. SPX monthlies) or "PM"
    "exercise": "european",  # "european" | "american"
    # Time of the quote (tz-aware) when the feed has it: used to drop stale quotes.
    "quote_time": pd.NaT,
    # Exact settlement instant when the feed has it (tz-aware); otherwise derived from the expiry
    # date, the settlement style and the early-close calendar (see CleaningConfig).
    "expiry_time": pd.NaT,
    # True for contracts with a non-standard deliverable (OCC adjusted series after a split,
    # merger or special dividend). Their prices are not comparable with standard contracts.
    "adjusted": False,
}


class SchemaError(ValueError):
    pass


@dataclass
class OptionChain:
    """A snapshot of listed options on one underlying.

    Attributes
    ----------
    underlying : ticker of the underlying (e.g. "SPX")
    spot : underlying price at ``valuation_time``
    valuation_time : tz-aware timestamp of the snapshot
    quotes : one row per contract, see ``REQUIRED_COLUMNS`` / ``OPTIONAL_COLUMNS``
    source : provider identifier (for audit / lineage)
    dividends : optional cash dividend schedule, columns ``ex_date`` and ``amount`` (per share).
        Used to de-Americanise single-stock / ETF quotes; without it all carry is treated as a
        continuous yield implied from put-call parity.
    spot_time : optional time the spot was observed (tz-aware); publish.check flags a spot that
        lags the snapshot.
    rates : optional zero curve, columns ``T`` (years) and ``rate`` (continuously compounded).
        When given, discount factors come from it instead of from put-call parity (which is
        biased for American options).
    """

    underlying: str
    spot: float
    valuation_time: pd.Timestamp
    quotes: pd.DataFrame
    source: str = "unknown"
    metadata: dict = field(default_factory=dict)
    dividends: pd.DataFrame | None = None
    rates: pd.DataFrame | None = None
    spot_time: pd.Timestamp | None = None   # when the spot was observed (checked by publish.check)

    def __post_init__(self):
        self.valuation_time = pd.Timestamp(self.valuation_time)
        if self.valuation_time.tzinfo is None:
            self.valuation_time = self.valuation_time.tz_localize("America/New_York")
        self.quotes = normalize_quotes(self.quotes)
        if self.spot_time is not None:
            self.spot_time = pd.Timestamp(self.spot_time)
            if self.spot_time.tzinfo is None:
                self.spot_time = self.spot_time.tz_localize("America/New_York")
        if not np.isfinite(self.spot) or self.spot <= 0:
            raise SchemaError(f"invalid spot {self.spot!r}")
        if self.dividends is not None:
            d = self.dividends
            if not {"ex_date", "amount"} <= set(d.columns):
                raise SchemaError("dividends need columns ex_date and amount")
            amt = pd.to_numeric(d["amount"], errors="coerce")
            if amt.isna().any() or (amt < 0).any() or pd.to_datetime(d["ex_date"], errors="coerce").isna().any():
                raise SchemaError("dividends: every row needs a valid ex_date and a non-negative amount")
            self.dividends = pd.DataFrame({"ex_date": pd.to_datetime(d["ex_date"]), "amount": amt.astype(float)})
        if self.rates is not None:
            r = self.rates
            if not {"T", "rate"} <= set(r.columns):
                raise SchemaError("rates need columns T and rate")
            T, rate = pd.to_numeric(r["T"], errors="coerce"), pd.to_numeric(r["rate"], errors="coerce")
            if T.isna().any() or rate.isna().any() or (T <= 0).any() or len(T) == 0 or (rate.abs() > 1).any():
                raise SchemaError("rates: T must be > 0 and rate a finite decimal (e.g. 0.043)")
            self.rates = pd.DataFrame({"T": T.astype(float), "rate": rate.astype(float)}).sort_values("T")

    def discount_factor(self, T: float) -> float | None:
        """exp(-r(T) T) from the zero curve (flat beyond its ends), or None without one."""
        if self.rates is None:
            return None
        r = float(np.interp(T, self.rates["T"], self.rates["rate"]))
        return float(np.exp(-r * T))

    @property
    def expiries(self) -> list:
        return sorted(self.quotes["expiry"].unique())

    def summary(self) -> dict:
        q = self.quotes
        return {
            "underlying": self.underlying,
            "source": self.source,
            "spot": self.spot,
            "valuation_time": self.valuation_time.isoformat(),
            "n_quotes": int(len(q)),
            "n_expiries": int(q["expiry"].nunique()),
        }


def normalize_quotes(df: pd.DataFrame) -> pd.DataFrame:
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise SchemaError(f"quotes missing required columns {missing}")
    out = df.copy()
    for col, default in OPTIONAL_COLUMNS.items():
        if col not in out.columns:
            out[col] = default
    out["expiry"] = pd.to_datetime(out["expiry"]).dt.normalize()
    if getattr(out["expiry"].dt, "tz", None) is not None:
        out["expiry"] = out["expiry"].dt.tz_localize(None)
    out["option_type"] = out["option_type"].astype(str).str.upper().str[0]
    bad_type = ~out["option_type"].isin(["C", "P"])
    if bad_type.any():
        raise SchemaError(f"option_type must be C/P, got {out.loc[bad_type, 'option_type'].unique()[:5]}")
    for col in ["strike", "bid", "ask", "last", "volume", "open_interest", "bid_size", "ask_size"]:
        out[col] = pd.to_numeric(out[col], errors="coerce")
    out["settlement"] = out["settlement"].fillna("PM").astype(str).str.upper()
    out["exercise"] = out["exercise"].fillna("european").astype(str).str.lower()
    out["adjusted"] = out["adjusted"].fillna(False).astype(bool)
    et = pd.to_datetime(out["expiry_time"], errors="coerce", utc=True)
    if out["expiry_time"].notna().sum() != et.notna().sum():
        raise SchemaError("expiry_time must be timestamps (tz-aware, or UTC)")
    out["expiry_time"] = et
    qt = pd.to_datetime(out["quote_time"], errors="coerce", utc=True)
    if out["quote_time"].notna().sum() != qt.notna().sum():
        raise SchemaError("quote_time must be timestamps (tz-aware, or UTC)")
    out["quote_time"] = qt
    out["root"] = out["root"].fillna("").astype(str).str.upper()
    cols = REQUIRED_COLUMNS + list(OPTIONAL_COLUMNS)
    extra = [c for c in out.columns if c not in cols]
    return out[cols + extra].sort_values(["expiry", "strike", "option_type"]).reset_index(drop=True)
