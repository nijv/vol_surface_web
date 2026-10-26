"""Quote-level cleaning. Every rule is recorded in a ``CleaningReport`` so each dropped
quote can be explained."""
from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from ..config import CleaningConfig
from ..data.schema import OptionChain
from .clock import expiry_datetime, year_fraction

_ADJUSTED_ROOT = r"[A-Z.]+\d+"  # OCC adjusted series: standard root followed by digits


@dataclass
class CleaningReport:
    n_input: int = 0
    dropped: dict = field(default_factory=dict)  # rule -> count
    n_output: int = 0
    n_bounds: int = 0                             # one-sided (ask-only) quotes kept as upper bounds

    def drop(self, rule: str, n: int):
        if n:
            self.dropped[rule] = self.dropped.get(rule, 0) + int(n)

    def to_dict(self) -> dict:
        return {"n_input": self.n_input, "n_output": self.n_output, "n_bounds": self.n_bounds,
                "dropped": dict(self.dropped)}


def _apply(df: pd.DataFrame, keep: pd.Series, rule: str, report: CleaningReport) -> pd.DataFrame:
    keep = keep.fillna(False).astype(bool)
    report.drop(rule, int((~keep).sum()))
    return df[keep]


def basic_filters(chain: OptionChain, cfg: CleaningConfig, report: CleaningReport) -> pd.DataFrame:
    """Contract-level sanity filters that need no model at all. Adds the columns
    ``expiry_dt`` (settlement instant), ``T`` (years), ``mid`` and ``spread``.

    Zero bids are kept: on illiquid names most contracts have no bid, and their ask is still
    an upper bound on the price. ``quotes.build_market_data`` decides how each quote is used
    (two-sided quotes are fitted, ask-only quotes become upper bounds)."""
    q = chain.quotes.copy()
    report.n_input = len(q)
    if cfg.roots:
        q = _apply(q, q["root"].isin([r.upper() for r in cfg.roots]), "root_not_selected", report)
    adjusted = q["adjusted"]
    if cfg.drop_adjusted_roots:
        adjusted = adjusted | (q["root"].str.fullmatch(_ADJUSTED_ROOT) & (q["root"] != chain.underlying.upper()))
    q = _apply(q, ~adjusted, "adjusted_contract", report)

    # A provider-given settlement instant (expiry_time, tz-aware) wins over the rule-based one.
    keys = list(zip(q["expiry"], q["settlement"]))
    instant = {key: expiry_datetime(key[0], key[1], cfg.am_settlement_time, cfg.pm_settlement_time, cfg.timezone,
                                    cfg.early_close_dates, cfg.early_close_time)
               for key in set(keys)}                  # one per (expiry, settlement), not per quote
    rule = [instant[key] for key in keys]
    given = q["expiry_time"]
    q["expiry_dt"] = [g.tz_convert(cfg.timezone) if pd.notna(g) else r for g, r in zip(given, rule)]
    if cfg.same_day_keep_pm:
        pm_days = set(q.loc[q["settlement"] != "AM", "expiry"])
        q = _apply(q, ~((q["settlement"] == "AM") & q["expiry"].isin(pm_days)), "am_same_day_as_pm", report)
    q["T"] = year_fraction(chain.valuation_time, q["expiry_dt"])
    q = _apply(q, q["T"] * 365.0 >= cfg.min_days, "too_short_maturity", report)
    q = _apply(q, q["T"] <= cfg.max_years, "too_long_maturity", report)
    q = _apply(q, q["strike"] > 0, "bad_strike", report)
    if q["quote_time"].notna().any():
        age = (chain.valuation_time - q["quote_time"]).dt.total_seconds()
        q = _apply(q, q["quote_time"].isna() | (age <= cfg.max_quote_age_seconds), "stale_quote", report)
    q = _apply(q, q["bid"].notna() & q["ask"].notna(), "missing_quote", report)
    q = _apply(q, q["ask"] >= q["bid"], "crossed_quote", report)
    q = _apply(q, (q["ask"] > 0) & (q["bid"] >= 0), "no_ask", report)
    q["mid"] = 0.5 * (q["bid"] + q["ask"])
    q["spread"] = q["ask"] - q["bid"]
    dup = q.duplicated(["expiry_dt", "strike", "option_type"], keep="first")
    q = _apply(q, ~dup, "duplicate", report)
    return q.reset_index(drop=True)
