import time

import numpy as np
import pandas as pd
import pytest
from scipy.special import ndtr

from volsurf.black import black_price
from volsurf.data import SyntheticProvider
from volsurf.history import MetricsHistory
from volsurf.metrics import expiry_metrics, strike_at_delta, surface_metrics
from volsurf.runner import run_universe


def test_delta_strikes_hit_their_delta(result):
    for f in result.fits:
        for d in (0.10, 0.25, 0.50):
            for call in (True, False):
                k = strike_at_delta(f, d, call)
                s = float(f.implied_vol(k)) * np.sqrt(f.T)
                nd1 = ndtr(-k / s + 0.5 * s)
                assert abs((nd1 if call else nd1 - 1.0) - (d if call else -d)) < 1e-9


def test_expiry_metrics_are_consistent(result):
    for f in result.fits:
        m = expiry_metrics(f)
        straddle = 2 * float(black_price(f.forward, f.forward, f.T, f.atm_vol, True, f.df))
        assert m["straddle"] == pytest.approx(straddle, rel=1e-12)
        assert m["vol_p25"] > m["vol_c25"] and m["rr25"] < 0      # equity skew (Heston rho < 0)
        assert m["strike_p25"] < m["strike_c50"] < m["strike_c25"]


def test_constant_maturity_is_exact_at_a_fitted_expiry(result):
    sm = surface_metrics(result)
    f30 = min(result.fits, key=lambda f: abs(f.T * 365 - 30))
    from volsurf.metrics import _interp_cm
    assert _interp_cm(sm["expiries"], f30.T * 365, "atm_vol") == pytest.approx(f30.atm_vol, rel=1e-12)
    cm = sm["constant_maturity"]
    assert all(np.isfinite(v) for v in cm.values())


def test_iv_rank_and_percentile(tmp_path):
    h = MetricsHistory(tmp_path / "h.db")
    base = pd.Timestamp("2026-01-02 15:00", tz="America/New_York")
    vals = np.linspace(0.10, 0.30, 30)
    for i, v in enumerate(vals):
        h.record({"underlying": "X", "valuation_time": (base + pd.Timedelta(days=i)).isoformat(),
                  "constant_maturity": {"atm_vol_30d": float(v)}})
    today = {"underlying": "X", "valuation_time": (base + pd.Timedelta(days=30)).isoformat(),
             "constant_maturity": {"atm_vol_30d": 0.20}}
    r = h.rank(today)
    assert r["atm_vol_30d_rank"] == pytest.approx(50.0) and r["history_days"] == 31
    assert r["atm_vol_30d_percentile"] == pytest.approx(100 * np.mean(vals < 0.20))
    assert MetricsHistory(tmp_path / "new.db").rank(today)["atm_vol_30d_rank"] is None   # too little history
    # the last refresh of a day wins
    h.record({**today, "constant_maturity": {"atm_vol_30d": 0.5}})
    h.record({**today, "valuation_time": (base + pd.Timedelta(days=30, hours=-2)).isoformat(),
              "constant_maturity": {"atm_vol_30d": 0.1}})
    assert h.series("X").iloc[-1] == 0.5


class SlowProvider(SyntheticProvider):
    def fetch(self, ticker="SYN"):
        if ticker == "HANG":
            time.sleep(600)
        if ticker == "BAD":
            raise ConnectionError("feed down")
        return super().fetch(ticker)


def test_runner_contains_timeouts_and_errors(tmp_path):
    state = {}
    cfg = {"fit": {"refine": "none"}}
    out = run_universe(SlowProvider(), ["SYN"], state, cfg, workers=1, timeout=120,
                       history=MetricsHistory(tmp_path / "h.db"))
    assert out["SYN"]["status"] == "new" and state["SYN"]["last_good"] is not None
    assert out["SYN"]["metrics"]["iv_rank"]["history_days"] == 1
    state["HANG"] = {"last_good": state["SYN"]["last_good"]}
    t0 = time.time()
    out = run_universe(SlowProvider(), ["SYN", "HANG", "BAD"], state, cfg, workers=2, timeout=8)
    assert time.time() - t0 < 60
    assert out["SYN"]["status"] == "new"
    assert out["HANG"]["error"].startswith("timeout") and out["HANG"]["status"] in ("kept_last_good", "none")
    assert out["BAD"]["error"].startswith("ConnectionError") and out["BAD"]["status"] == "none"


class CrashProvider(SyntheticProvider):
    def fetch(self, ticker="SYN"):
        if ticker == "DIE":
            import os
            os._exit(9)              # like an out-of-memory kill: no result, no exception
        return super().fetch(ticker)


class LockedHistory:
    def record(self, metrics):
        raise OSError("database is locked")

    def rank(self, metrics):
        raise OSError("database is locked")


def test_runner_reports_a_dead_worker_at_once_and_contains_history_errors():
    t0 = time.time()
    out = run_universe(CrashProvider(), ["DIE", "SYN"], {}, {"fit": {"refine": "none"}}, workers=1, timeout=300,
                       history=LockedHistory())
    assert time.time() - t0 < 120                                  # not the 300 s timeout
    assert out["DIE"]["error"].startswith("worker process died") and out["DIE"]["status"] == "none"
    assert out["SYN"]["status"] == "new" and out["SYN"]["metrics"]["iv_rank"] is None
    assert "locked" in out["SYN"]["history_error"]
