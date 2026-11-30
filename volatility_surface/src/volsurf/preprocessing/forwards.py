"""Implied forwards and discount factors from put-call parity.

For European options at a common expiry:   C(K) - P(K) = DF * (F - K).

So C_mid - P_mid is a straight line in K: a weighted linear regression over the put/call
pairs closest to the money gives DF = -slope and F = intercept / DF. This recovers the
forward the market is actually pricing (rates, dividends, borrow) without any external
rate curve or dividend forecast.

When the slope is too noisy (very short expiries), DF is fixed from a reference rate and
only F is read from parity.

For American options (ETFs, single stocks) parity is only approximate; restricting to
near-ATM pairs keeps the early-exercise bias small.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..config import ForwardConfig

log = logging.getLogger(__name__)


@dataclass
class ForwardEstimate:
    expiry_dt: pd.Timestamp
    T: float
    forward: float
    df: float
    n_pairs: int
    method: str        # "parity_regression" | "parity_fixed_df" | "fallback_carry"

    @property
    def rate(self) -> float:
        return -np.log(self.df) / self.T

    def to_dict(self) -> dict:
        return {"expiry": self.expiry_dt.isoformat(), "T": self.T, "forward": self.forward,
                "df": self.df, "rate": self.rate, "n_pairs": self.n_pairs, "method": self.method}


def parity_pairs(q: pd.DataFrame, spot: float, max_pairs: int) -> pd.DataFrame:
    """Strikes quoted for both a call and a put, closest to the money first.
    ``y = C_mid - P_mid``; ``var`` is the quote uncertainty (half-spreads squared)."""
    c = q[q["option_type"] == "C"].set_index("strike")
    p = q[q["option_type"] == "P"].set_index("strike")
    common = c.index.intersection(p.index)
    pr = pd.DataFrame({
        "K": common.to_numpy(dtype=float),
        "y": (c.loc[common, "mid"] - p.loc[common, "mid"]).to_numpy(),
        "var": (c.loc[common, "spread"] ** 2 + p.loc[common, "spread"] ** 2).to_numpy() / 4.0,
    })
    pr["dist"] = np.abs(np.log(pr["K"] / spot))
    return pr.nsmallest(max_pairs, "dist")


def estimate_forwards(q: pd.DataFrame, spot: float, cfg: ForwardConfig, discount=None) -> dict:
    """Return {expiry_dt: ForwardEstimate} for every expiry in the cleaned quotes.

    ``discount`` (optional) maps T to a discount factor from a rate curve; DF is then fixed from
    it and only F is read from parity."""
    out = {}
    for exp, g in q.groupby("expiry_dt"):
        T = float(g["T"].iloc[0])
        pr = parity_pairs(g, spot, cfg.max_pairs)
        df_curve = discount(T) if discount is not None else None
        if df_curve is None and len(pr) >= cfg.min_pairs and T >= cfg.short_end_years:
            # Weighted least squares: y = a + b K, weights = 1 / quote variance.
            sw = 1.0 / np.sqrt(np.maximum(pr["var"].to_numpy(), 1e-8))
            X = np.column_stack([np.ones(len(pr)), pr["K"].to_numpy()])
            a, b = np.linalg.lstsq(X * sw[:, None], pr["y"].to_numpy() * sw, rcond=None)[0]
            df = -b
            if df > 0:
                fwd = a / df
                rate_ok = cfg.rate_min <= -np.log(df) / T <= cfg.rate_max
                if rate_ok and abs(np.log(fwd / spot)) <= cfg.max_log_fwd_spot:
                    out[exp] = ForwardEstimate(exp, T, float(fwd), float(df), len(pr), "parity_regression")
                    continue
        # Very short expiries: the slope (DF) is too noisy to identify. Fix DF from the rate
        # curve (or a reference rate) and still read F from parity: F = K + (C - P) / DF.
        df = df_curve if df_curve is not None else float(np.exp(-cfg.fallback_rate * T))
        if len(pr) >= 1:
            w = 1.0 / np.maximum(pr["var"].to_numpy(), 1e-8)
            fwd = float(np.average(pr["K"].to_numpy() + pr["y"].to_numpy() / df, weights=w))
            if abs(np.log(fwd / spot)) <= cfg.max_log_fwd_spot:
                out[exp] = ForwardEstimate(exp, T, fwd, df, len(pr), "parity_fixed_df")
                continue
        # No usable pairs at all: assume a flat carry.
        log.warning("forward fallback (carry) used for %s", exp)
        fwd = spot * np.exp((-np.log(df) / T - cfg.fallback_div_yield) * T)
        out[exp] = ForwardEstimate(exp, T, float(fwd), df, 0, "fallback_carry")
    return out
