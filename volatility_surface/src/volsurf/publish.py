"""What reaches users: checks on a fitted surface and the choice between it and the last good one.

``check`` returns blocking reasons (the surface must not be shown) and warnings (shown, but worth
monitoring). ``select`` publishes a new surface that passes, and otherwise keeps the last good
surface while it is recent enough, so a bad snapshot (stale feed, crossed data, a failed fit)
never replaces a good surface on screen.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from .config import PublishConfig
from .pipeline import SmileResult


@dataclass
class PublishCheck:
    ok: bool
    reasons: list = field(default_factory=list)    # blocking
    warnings: list = field(default_factory=list)

    def to_dict(self) -> dict:
        return {"ok": self.ok, "reasons": list(self.reasons), "warnings": list(self.warnings)}


def check(res: SmileResult, last: SmileResult | None = None, cfg: PublishConfig | None = None) -> PublishCheck:
    cfg = cfg or PublishConfig()
    reasons, warnings = [], []
    if not res.fits:
        return PublishCheck(False, ["no expiry could be fitted"])
    if not res.arbitrage_free:
        reasons.append("surface not certified arbitrage free")
    # on the fallback slice = shown as the nudged previous slice. An eSSVI fallback that the SVI
    # refinement then fitted to the expiry's own quotes (slice_model "svi") is a normal fit.
    fb = [f for f in res.fits if "fallback" in f.note and f.slice_model == "essvi"]
    if cfg.block_high_grade_fallback and any(f.grade == "high" for f in fb):
        reasons.append("a high-grade expiry fell back to the previous slice")
    if len(fb) > cfg.max_fallback_share * len(res.fits):
        reasons.append(f"{len(fb)} of {len(res.fits)} expiries on the fallback slice")
    chain = res.market.chain if res.market is not None else None
    if chain is not None and chain.spot_time is not None:
        lag = abs((chain.spot_time - chain.valuation_time).total_seconds())
        if lag > cfg.max_spot_lag_seconds:
            reasons.append(f"spot is {lag:.0f}s away from the option snapshot")
    if res.market is not None:
        rep = res.market.report
        if rep.n_input and rep.dropped.get("stale_quote", 0) > cfg.max_stale_share * rep.n_input:
            reasons.append(f"{rep.dropped['stale_quote']} of {rep.n_input} quotes stale")
    if any(f.grade == "low" for f in res.fits):
        warnings.append("low-grade expiries: show as low confidence")
    if last is not None:
        prev = {f.expiry_dt: f.atm_vol for f in last.fits}
        for f in res.fits:
            if f.expiry_dt in prev and f.grade == "high":
                jump = 100.0 * abs(f.atm_vol - prev[f.expiry_dt])
                if jump > cfg.warn_atm_jump_vol_pts:
                    warnings.append(f"{f.expiry_dt.date()}: ATM vol moved {jump:.1f} vol points")
        if last.method and res.method and last.method != res.method:
            warnings.append(f"variant changed {last.method} -> {res.method}")
    return PublishCheck(not reasons, reasons, warnings)


def select(new: SmileResult | None, new_check: PublishCheck | None, last_good: SmileResult | None,
           now: pd.Timestamp | None = None, cfg: PublishConfig | None = None):
    """(surface to show, status): status is "new", "kept_last_good" or "none"."""
    cfg = cfg or PublishConfig()
    if new is not None and new_check is not None and new_check.ok:
        return new, "new"
    if last_good is not None and last_good.valuation_time is not None:
        now = now if now is not None else (new.valuation_time if new is not None else pd.Timestamp.now(tz="UTC"))
        if (now - last_good.valuation_time).total_seconds() <= 60.0 * cfg.max_last_good_age_minutes:
            return last_good, "kept_last_good"
    return None, "none"
