"""Synthetic but realistic SPX-like option market generated from the Heston model.

Purpose: a reproducible, licence-free test market with a *known* truth (true forwards,
discount factors and prices), used by the tests and the demo. On top of exact Heston
prices it adds the defects real chains show, so the cleaning stage is exercised:

* bid/ask spreads widening with price, tick rounding (0.05 / 0.10);
* noisy mids inside the spread;
* crossed quotes (bid > ask);
* rates and dividends, so the forward differs from spot and must be implied.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .base import OptionChainProvider
from .schema import OptionChain

trapezoid = getattr(np, "trapezoid", None) or np.trapz  # numpy 1.x / 2.x


@dataclass(frozen=True)
class HestonParams:
    v0: float = 0.025     # initial variance (~15.8% vol)
    kappa: float = 2.0    # mean-reversion speed
    theta: float = 0.045  # long-run variance (~21% vol)
    xi: float = 0.9       # vol of vol
    rho: float = -0.72    # spot/vol correlation (drives the skew)


def heston_cf(u, T, p: HestonParams):
    """Characteristic function of ln(S_T / F_T) (Albrecher et al. 'little trap' form)."""
    iu = 1j * u
    b = p.kappa - p.rho * p.xi * iu
    d = np.sqrt(b * b + p.xi**2 * (iu + u * u))
    g = (b - d) / (b + d)
    e = np.exp(-d * T)
    C = p.kappa * p.theta / p.xi**2 * ((b - d) * T - 2.0 * np.log((1.0 - g * e) / (1.0 - g)))
    D = (b - d) / p.xi**2 * (1.0 - e) / (1.0 - g * e)
    return np.exp(C + D * p.v0)


def heston_call_normalized(k, T, p: HestonParams, n: int = 8000):
    """Undiscounted call / forward via the Lewis (2001) formula:
    C/F = 1 - e^{k/2}/pi * int_0^inf Re[e^{-iuk} phi(u - i/2)] / (u^2 + 1/4) du."""
    k = np.atleast_1d(np.asarray(k, dtype=float))
    w_ref = max(min(p.v0, p.theta), 1e-4) * T
    u = np.linspace(1e-10, 14.0 / np.sqrt(w_ref) + 50.0, n)
    phi = heston_cf(u - 0.5j, T, p)
    integrand = np.real(np.exp(-1j * np.outer(k, u)) * phi[None, :]) / (u * u + 0.25)[None, :]
    return 1.0 - np.exp(0.5 * k) / np.pi * trapezoid(integrand, u, axis=1)


class SyntheticProvider(OptionChainProvider):
    name = "synthetic-heston"

    def __init__(self, spot: float = 5000.0, r: float = 0.042, q: float = 0.013,
                 heston: HestonParams | None = None,
                 days=(3, 7, 14, 21, 30, 45, 63, 91, 126, 182, 273, 365, 547, 730),
                 seed: int = 7, n_crossed: int = 6, valuation_time="2026-09-25 15:45"):
        self.spot, self.r, self.q = spot, r, q
        self.heston = heston or HestonParams()
        self.days = days
        self.rng = np.random.default_rng(seed)
        self.n_crossed = n_crossed
        self.valuation_time = pd.Timestamp(valuation_time, tz="America/New_York")
        self.truth: pd.DataFrame | None = None

    @staticmethod
    def _strike_step(T: float) -> float:
        return 1.0 if T < 0.01 else 5.0 if T < 0.1 else 10.0 if T < 0.3 else 25.0 if T < 1.0 else 50.0

    def fetch(self, ticker: str = "SYN") -> OptionChain:
        rng = self.rng
        rows, truth = [], []
        vt = self.valuation_time
        for d in self.days:
            expiry = (vt + pd.Timedelta(days=d)).normalize()
            T = (expiry + pd.Timedelta(hours=16) - vt).total_seconds() / (365.0 * 86400.0)
            F = self.spot * np.exp((self.r - self.q) * T)
            DF = np.exp(-self.r * T)
            sd = max(0.22, np.sqrt(self.heston.theta)) * np.sqrt(T)
            step = self._strike_step(T)
            strikes = np.arange(np.ceil(F * np.exp(-5 * sd) / step) * step, F * np.exp(3 * sd), step)
            k = np.log(strikes / F)
            c_norm = heston_call_normalized(k, T, self.heston)
            c_norm = np.maximum(c_norm, np.maximum(1 - np.exp(k), 0) + 1e-16)
            for cp in ("C", "P"):
                norm = c_norm if cp == "C" else c_norm - (1.0 - np.exp(k))
                px = DF * F * np.maximum(norm, 0.0)                     # true price
                tick = np.where(px < 3.0, 0.05, 0.10)
                spread = np.minimum(0.05 + 0.03 * px + 0.2 * np.sqrt(T), 25.0)
                mid = px + rng.uniform(-0.25, 0.25, px.size) * spread  # noisy mid
                bid = np.maximum(np.floor((mid - spread / 2) / tick) * tick, 0.0)
                ask = np.maximum(np.ceil((mid + spread / 2) / tick) * tick, tick)
                for i, K in enumerate(strikes):
                    rows.append({"expiry": expiry, "strike": K, "option_type": cp,
                                 "bid": round(bid[i], 2), "ask": round(ask[i], 2),
                                 "volume": int(rng.poisson(50)), "open_interest": int(rng.poisson(900)),
                                 "root": ticker, "settlement": "PM", "exercise": "european"})
                    truth.append({"expiry": expiry, "strike": K, "option_type": cp, "T": T,
                                  "forward": F, "df": DF, "price": px[i]})
        q = pd.DataFrame(rows)
        # --- inject crossed quotes (bid > ask) --------------------------------------
        liquid = q.index[q["bid"] > 1.0]
        crossed = rng.choice(liquid, size=min(self.n_crossed, len(liquid)), replace=False)
        q.loc[crossed, ["bid", "ask"]] = q.loc[crossed, ["ask", "bid"]].to_numpy() + np.array([0.1, 0.0])
        q["defect"] = ""
        q.loc[crossed, "defect"] = "crossed"
        self.truth = pd.DataFrame(truth)
        return OptionChain(ticker, self.spot, vt, q, source=self.name,
                           metadata={"r": self.r, "q": self.q, "heston": self.heston.__dict__})

    def true_implied_vol(self) -> pd.DataFrame:
        """True Black implied vol of every generated contract (for validation)."""
        from ..black import implied_vol

        t = self.truth
        return t.assign(iv=implied_vol(t["price"], t["forward"], t["strike"], t["T"],
                                       (t["option_type"] == "C").to_numpy(), t["df"]))
