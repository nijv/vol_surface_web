"""Daily history of surface metrics per underlying, for IV rank and IV percentile.

One row per (underlying, trading date): the last refresh of the day overwrites earlier ones.
Stored in SQLite (standard library, a single file; every query is parameterised).

* IV rank = (today - min) / (max - min) over the lookback, in [0, 100].
* IV percentile = share of the lookback days with a value below today's, in [0, 100].

Both use the history *before* today plus today, and are None until ``min_days`` days exist, so a
new listing never shows a rank built on a handful of days.
"""
from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pandas as pd

LOOKBACK_DAYS = 252
MIN_DAYS = 20
TRACKED = ("atm_vol_30d", "atm_vol_7d", "atm_vol_90d", "rr25_30d", "bf25_30d")


class MetricsHistory:
    def __init__(self, path: str | Path):
        self.path = str(path)
        with self._con() as con:
            con.execute("""CREATE TABLE IF NOT EXISTS daily (
                               underlying TEXT NOT NULL, day TEXT NOT NULL, valuation_time TEXT NOT NULL,
                               metrics TEXT NOT NULL, PRIMARY KEY (underlying, day))""")

    @contextmanager
    def _con(self):
        """A connection that commits on success and is always closed (sqlite3's own context
        manager commits but leaves the connection open)."""
        con = sqlite3.connect(self.path, timeout=30)
        try:
            with con:
                yield con
        finally:
            con.close()

    def record(self, metrics: dict) -> None:
        """Store the constant-maturity metrics of a surface (metrics.surface_metrics output)."""
        vt = pd.Timestamp(metrics["valuation_time"]).tz_convert("America/New_York")
        cm = {k: (None if v is None or not np.isfinite(v) else float(v))
              for k, v in metrics["constant_maturity"].items() if k in TRACKED}
        with self._con() as con:
            con.execute("INSERT INTO daily VALUES (?, ?, ?, ?) ON CONFLICT(underlying, day) DO UPDATE SET "
                        "valuation_time = excluded.valuation_time, metrics = excluded.metrics "
                        "WHERE excluded.valuation_time >= daily.valuation_time",
                        (metrics["underlying"], vt.date().isoformat(), vt.isoformat(), json.dumps(cm)))

    def series(self, underlying: str, key: str = "atm_vol_30d", before: str | None = None,
               lookback: int = LOOKBACK_DAYS) -> pd.Series:
        """Daily values of ``key`` (oldest first), the last ``lookback`` days up to ``before``."""
        q = "SELECT day, metrics FROM daily WHERE underlying = ?"
        args: list = [underlying]
        if before is not None:
            q += " AND day < ?"
            args.append(before)
        q += " ORDER BY day DESC LIMIT ?"
        args.append(int(lookback))
        with self._con() as con:
            rows = con.execute(q, args).fetchall()
        vals = {d: json.loads(m).get(key) for d, m in rows}
        s = pd.Series({d: v for d, v in vals.items() if v is not None}, dtype=float)
        return s.sort_index()

    def rank(self, metrics: dict, key: str = "atm_vol_30d", lookback: int = LOOKBACK_DAYS,
             min_days: int = MIN_DAYS) -> dict:
        """IV rank and percentile of today's ``key`` against the previous lookback - 1 days."""
        today = metrics["constant_maturity"].get(key)
        day = pd.Timestamp(metrics["valuation_time"]).tz_convert("America/New_York").date().isoformat()
        past = self.series(metrics["underlying"], key, before=day, lookback=lookback - 1)
        if today is None or not np.isfinite(today) or len(past) + 1 < min_days:
            return {f"{key}_rank": None, f"{key}_percentile": None, "history_days": len(past) + 1}
        vals = np.append(past.to_numpy(), today)
        lo, hi = float(vals.min()), float(vals.max())
        rank = 100.0 * (today - lo) / (hi - lo) if hi > lo else 50.0
        pct = 100.0 * float(np.mean(past.to_numpy() < today)) if len(past) else 50.0
        return {f"{key}_rank": rank, f"{key}_percentile": pct, "history_days": len(vals)}
