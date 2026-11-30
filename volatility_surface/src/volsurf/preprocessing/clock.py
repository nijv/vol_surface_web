"""Time-to-expiry. Precision matters: a one-hour error on a 1-day option is a ~4%
error in total variance. We measure ACT/365 in seconds from the snapshot time to the
contract's settlement instant (AM-settled contracts expire on the opening print)."""
from __future__ import annotations

import numpy as np
import pandas as pd

SECONDS_PER_YEAR = 365.0 * 86400.0


def expiry_datetime(expiry, settlement: str, am_time="09:30", pm_time="16:00", tz="America/New_York",
                    early_close_dates=(), early_close_time="13:00"):
    """Settlement instant: the opening print for AM-settled contracts, the close for PM-settled ones
    (the early close on the dates in ``early_close_dates``, YYYY-MM-DD)."""
    day = pd.Timestamp(expiry).normalize()
    if str(settlement).upper() == "AM":
        hhmm = am_time
    else:
        hhmm = early_close_time if day.strftime("%Y-%m-%d") in set(early_close_dates) else pm_time
    h, m = (int(x) for x in hhmm.split(":"))
    return (day + pd.Timedelta(hours=h, minutes=m)).tz_localize(tz)


def year_fraction(valuation_time: pd.Timestamp, expiry_dt) -> np.ndarray | float:
    delta = pd.to_datetime(expiry_dt) - valuation_time
    if isinstance(delta, pd.Timedelta):
        return delta.total_seconds() / SECONDS_PER_YEAR
    return np.asarray(delta.dt.total_seconds() / SECONDS_PER_YEAR, dtype=float)
