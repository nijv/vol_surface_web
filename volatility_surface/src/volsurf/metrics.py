"""Derived metrics for the app: ATM term structure, skew, IV by delta and expected move.

Conventions (stated once, used everywhere):

* Deltas are undiscounted Black forward deltas: call N(d1), put N(d1) - 1, with
  d1 = -k / s + s / 2, s = sigma(k) sqrt(T), k = ln(K / F). On an arbitrage-free smile d1 is
  strictly decreasing in k (Fukasawa 2012), so every delta in (0, 1) has exactly one strike;
  it is found by bisection.
* 25-delta risk reversal RR25 = sigma(25d call) - sigma(25d put); butterfly
  BF25 = (sigma(25d call) + sigma(25d put)) / 2 - sigma_ATM, with ATM = the forward (k = 0).
* Expected move to expiry: one standard deviation F sigma_ATM sqrt(T), and the ATM straddle
  price DF F (2 N(s/2) - 1) * 2 (the market's priced move).
* Constant-maturity values (e.g. 30-day ATM IV) interpolate total variance linearly in T between
  the two surrounding expiries (no calendar arbitrage), flat in vol outside the fitted range.
  Skew at a constant maturity interpolates the delta vols the same way.
"""
from __future__ import annotations

import numpy as np
from scipy.special import ndtr

from .pipeline import SmileFit, SmileResult

DELTAS = (0.10, 0.25, 0.50)                      # put and call deltas reported per expiry
CONSTANT_MATURITIES = (7, 30, 60, 90, 180)       # days


def strike_at_delta(f: SmileFit, delta: float, call: bool, tol: float = 1e-12) -> float:
    """Log-moneyness k with forward delta ``delta`` (call) or ``-delta`` (put) on the smile."""
    target = delta if call else 1.0 - delta       # put delta -delta <=> N(d1) = 1 - delta
    s_atm = max(f.atm_vol * np.sqrt(f.T), 1e-8)
    lo, hi = -50.0 * s_atm, 50.0 * s_atm

    def nd1(k):
        s = float(f.implied_vol(k)) * np.sqrt(f.T)
        return ndtr(-k / s + 0.5 * s)

    if not (nd1(lo) >= target >= nd1(hi)):
        return np.nan
    for _ in range(200):                          # N(d1) decreasing in k
        mid = 0.5 * (lo + hi)
        if nd1(mid) > target:
            lo = mid
        else:
            hi = mid
        if hi - lo < tol:
            break
    return 0.5 * (lo + hi)


def expiry_metrics(f: SmileFit) -> dict:
    s = f.atm_vol * np.sqrt(f.T)
    out = {
        "expiry": f.expiry_dt.date().isoformat(), "days": f.T * 365.0, "atm_vol": f.atm_vol,
        "expected_move_1sd": f.forward * s,
        "straddle": 2.0 * f.df * f.forward * (2.0 * ndtr(0.5 * s) - 1.0) if np.isfinite(f.df) else np.nan,
        "grade": f.grade,
    }
    out["expected_move_1sd_pct"] = 100.0 * s
    for d in DELTAS:
        for call in (True, False):
            if d == 0.50 and not call:
                continue                          # 50d put = 50d call strike (same k)
            k = strike_at_delta(f, d, call)
            tag = f"{'c' if call else 'p'}{int(round(100 * d))}"
            out[f"vol_{tag}"] = float(f.implied_vol(k)) if np.isfinite(k) else np.nan
            out[f"strike_{tag}"] = f.forward * np.exp(k) if np.isfinite(k) else np.nan
            out[f"quoted_{tag}"] = bool(np.isfinite(k) and f.k_min <= k <= f.k_max)
    out["rr25"] = out["vol_c25"] - out["vol_p25"]
    out["bf25"] = 0.5 * (out["vol_c25"] + out["vol_p25"]) - f.atm_vol
    return out


def _interp_cm(rows: list[dict], days: float, key: str) -> float:
    """Constant-maturity value of a vol ``key``: total variance linear in T, flat vol outside."""
    T = np.array([r["days"] for r in rows]) / 365.0
    v = np.array([r[key] for r in rows], dtype=float)
    ok = np.isfinite(v)
    if not ok.any():
        return np.nan
    T, v = T[ok], v[ok]
    t = days / 365.0
    if t <= T[0]:
        return float(v[0])
    if t >= T[-1]:
        return float(v[-1])
    w = np.interp(t, T, v**2 * T)
    return float(np.sqrt(w / t))


def surface_metrics(res: SmileResult) -> dict:
    """Metrics for the app: per expiry and at constant maturities."""
    rows = [expiry_metrics(f) for f in res.fits]
    cm = {}
    for d in CONSTANT_MATURITIES:
        cm[f"atm_vol_{d}d"] = _interp_cm(rows, d, "atm_vol")
    for key in ("vol_c25", "vol_p25"):
        cm[f"{key}_30d"] = _interp_cm(rows, 30, key)
    cm["rr25_30d"] = cm["vol_c25_30d"] - cm["vol_p25_30d"]
    cm["bf25_30d"] = 0.5 * (cm["vol_c25_30d"] + cm["vol_p25_30d"]) - cm["atm_vol_30d"]
    near = [r for r in rows if r["days"] >= 7.0] or rows
    cm["term_slope_30_90"] = cm["atm_vol_90d"] - cm["atm_vol_30d"]          # > 0: contango
    return {"underlying": res.underlying,
            "valuation_time": res.valuation_time.isoformat() if res.valuation_time is not None else None,
            "spot": res.spot, "constant_maturity": cm, "expiries": rows,
            "front_expiry": near[0]["expiry"] if near else None}
