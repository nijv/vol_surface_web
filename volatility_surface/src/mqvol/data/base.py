from __future__ import annotations

import re
from abc import ABC, abstractmethod

import pandas as pd

from .schema import OptionChain

# European-exercise, cash-settled index option roots. Everything else is treated as
# American (single stocks, ETFs such as SPY / QQQ / IWM).
EUROPEAN_ROOTS = {
    "SPX", "SPXW", "SPXPM", "XSP", "NDX", "NDXP", "XND", "RUT", "RUTW", "MRUT",
    "VIX", "VIXW", "DJX", "OEX", "XEO",
}
# Roots whose standard monthly contracts settle on the opening print (AM settlement).
AM_SETTLED_ROOTS = {"SPX", "NDX", "RUT", "VIX", "DJX"}

_OCC = re.compile(r"^(?P<root>[A-Z0-9\^\.]+?)(?P<date>\d{6})(?P<cp>[CP])(?P<strike>\d{8})$")


def parse_occ_symbol(symbol: str) -> dict | None:
    """Parse an OCC-style symbol, e.g. ``SPXW251017C05800000``."""
    m = _OCC.match(symbol.strip().replace(" ", ""))
    if not m:
        return None
    return {
        "root": m["root"],
        "expiry": pd.Timestamp("20" + m["date"]),
        "option_type": m["cp"],
        "strike": int(m["strike"]) / 1000.0,
    }


def exercise_style(root: str) -> str:
    return "european" if root.upper() in EUROPEAN_ROOTS else "american"


def settlement_style(root: str) -> str:
    return "AM" if root.upper() in AM_SETTLED_ROOTS else "PM"


class OptionChainProvider(ABC):
    """Interface every market-data adapter implements."""

    name: str = "base"

    @abstractmethod
    def fetch(self, ticker: str) -> OptionChain:
        """Return a full option-chain snapshot for ``ticker``."""
