"""End-to-end: raw option chain -> cleaned quotes -> implied vols -> arbitrage-checked smiles.

The default model is an eSSVI surface (``essvi.py``): one smile per expiry, linked across
maturities and free of butterfly and calendar arbitrage by construction. Per-expiry raw SVI
(``svi.py``) is kept as ``fit.model = "svi"`` for comparison.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import arbitrage
from .config import REFINE_GRADES, Config
from .data.schema import OptionChain
from .essvi import SliceData, SSVISlice, fit_essvi
from .preprocessing import MarketData, build_market_data
from .refine import fit_surface
from .svi import SVIRaw, fit_svi

SVI_MIN_QUOTES = 5  # a 5-parameter raw SVI slice is not identified with fewer quotes


@dataclass
class SmileFit:
    expiry_dt: pd.Timestamp
    T: float
    forward: float
    params: SSVISlice | SVIRaw
    n_quotes: int
    rmse_iv_bp: float        # root-mean-square error vs mid IV, in basis points of vol
    pct_within_ba: float     # % of quotes where the model IV lies inside [bid IV, ask IV]
    min_g: float             # butterfly diagnostic: >= 0 means no butterfly arbitrage
    atm_vol: float
    n_ask_only: int = 0      # zero-bid quotes for this expiry
    pct_below_ask: float = np.nan  # % of them where the model price is <= the ask
    grade: str = ""          # data-quality grade (high / medium / low), see MarketData.quality
    # Range of the two-sided quotes (log-moneyness and strike). Outside it the smile is
    # extrapolation: a front end should show it as such (e.g. dashed).
    k_min: float = np.nan
    k_max: float = np.nan
    df: float = np.nan        # discount factor to expiry
    forward_method: str = ""  # see preprocessing.forwards.ForwardEstimate
    note: str = ""           # "ask bounds applied", "svi refined", "above ask" (an ask-only quote exceeded), "fallback"
    backbone: SSVISlice | None = None  # eSSVI slice (``params`` is its SVI refinement when refined)

    @property
    def slice_model(self) -> str:
        return "svi" if isinstance(self.params, SVIRaw) else "essvi"

    @property
    def butterfly_free(self) -> bool:
        return self.min_g >= -1e-10

    def implied_vol(self, k):
        return self.params.implied_vol(k, self.T)


@dataclass
class SmileResult:
    market: MarketData | None       # None for a result restored with from_dict
    fits: list[SmileFit]
    model: str = "essvi"
    calendar_crossings: tuple = ()  # (i, j) pairs of fitted expiries whose total variance crosses
    method: str = ""                # essvi model: "svi_capped" or "essvi" (see refine.fit_surface)
    method_streak: int = 0          # refreshes in a row the next tighter variant has qualified (sticky choice)
    underlying: str = ""
    valuation_time: pd.Timestamp | None = None
    spot: float = np.nan
    source: str = ""

    SCHEMA_VERSION = 1

    def to_dict(self) -> dict:
        """JSON-safe record of the published surface (NaN becomes None, times ISO 8601). It is what
        a front end consumes and what ``fit_smiles(previous=...)`` needs on the next refresh, so it
        can be stored between processes; ``from_dict`` restores it."""
        def num(x):
            x = float(x)
            return x if np.isfinite(x) else None

        exps = []
        for f in self.fits:
            raw, b = arbitrage.as_raw(f.params), f.backbone
            exps.append({
                "expiry": f.expiry_dt.date().isoformat(), "expiry_time": f.expiry_dt.isoformat(),
                "T": num(f.T), "forward": num(f.forward), "df": num(f.df), "forward_method": f.forward_method,
                "slice_model": f.slice_model, "svi": {k: num(v) for k, v in raw.to_dict().items()},
                "essvi": {k: num(v) for k, v in b.to_dict().items()} if b is not None else None,
                "atm_vol": num(f.atm_vol), "grade": f.grade, "note": f.note,
                "n_quotes": int(f.n_quotes), "n_ask_only": int(f.n_ask_only),
                "rmse_iv_bp": num(f.rmse_iv_bp), "pct_within_ba": num(f.pct_within_ba),
                "pct_below_ask": num(f.pct_below_ask), "min_g": num(f.min_g) if np.isfinite(f.min_g) else None,
                "butterfly_free": bool(f.butterfly_free),
                "k_quoted_min": num(f.k_min), "k_quoted_max": num(f.k_max),
                "strike_quoted_min": num(f.forward * np.exp(f.k_min)),
                "strike_quoted_max": num(f.forward * np.exp(f.k_max)),
            })
        return {
            "schema_version": self.SCHEMA_VERSION, "underlying": self.underlying, "source": self.source,
            "valuation_time": self.valuation_time.isoformat() if self.valuation_time is not None else None,
            "spot": num(self.spot), "model": self.model, "method": self.method,
            "method_streak": int(self.method_streak), "arbitrage_free": bool(self.arbitrage_free),
            "calendar_crossings": [list(c) for c in self.calendar_crossings], "expiries": exps,
            "data_report": self.market.report.to_dict() if self.market is not None else None,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "SmileResult":
        """Restore a result written by to_dict (without the market data)."""
        if d.get("schema_version") != cls.SCHEMA_VERSION:
            raise ValueError(f"unsupported surface schema_version {d.get('schema_version')!r}")

        def fl(x):
            return np.nan if x is None else float(x)

        fits = []
        for e in d["expiries"]:
            sv = SVIRaw(**{k: fl(v) for k, v in e["svi"].items()})
            bb = SSVISlice(**{k: fl(v) for k, v in e["essvi"].items()}) if e.get("essvi") else None
            params = bb if (e["slice_model"] == "essvi" and bb is not None) else sv
            fits.append(SmileFit(
                expiry_dt=pd.Timestamp(e["expiry_time"]), T=fl(e["T"]), forward=fl(e["forward"]), params=params,
                n_quotes=int(e["n_quotes"]), rmse_iv_bp=fl(e["rmse_iv_bp"]), pct_within_ba=fl(e["pct_within_ba"]),
                min_g=fl(e["min_g"]) if e["min_g"] is not None else -np.inf, atm_vol=fl(e["atm_vol"]),
                n_ask_only=int(e["n_ask_only"]), pct_below_ask=fl(e["pct_below_ask"]), grade=e["grade"],
                note=e["note"], backbone=bb, k_min=fl(e["k_quoted_min"]), k_max=fl(e["k_quoted_max"]),
                df=fl(e["df"]), forward_method=e["forward_method"]))
        vt = d.get("valuation_time")
        return cls(None, fits, d["model"], tuple(tuple(c) for c in d["calendar_crossings"]), d["method"],
                   int(d["method_streak"]), d["underlying"], pd.Timestamp(vt) if vt else None, fl(d["spot"]),
                   d.get("source", ""))

    @property
    def arbitrage_free(self) -> bool:
        return all(f.butterfly_free for f in self.fits) and not self.calendar_crossings

    @property
    def params(self) -> list:
        return [f.params for f in self.fits]

    def summary(self) -> pd.DataFrame:
        """One row per expiry. Every slice is given as raw SVI (``svi_*``, the same smile for
        eSSVI and refined slices) and, for eSSVI fits, with its backbone (``essvi_*``)."""
        rows = []
        for f in self.fits:
            raw = arbitrage.as_raw(f.params)
            b = f.backbone
            rows.append({
                "expiry": f.expiry_dt.date(), "days": round(f.T * 365, 1), "forward": f.forward,
                "n_quotes": f.n_quotes, "n_ask_only": f.n_ask_only, "grade": f.grade,
                "atm_vol_%": 100 * f.atm_vol, "rmse_iv_bp": f.rmse_iv_bp, "pct_within_ba": f.pct_within_ba,
                "pct_below_ask": f.pct_below_ask, "butterfly_free": f.butterfly_free, "note": f.note,
                "slice_model": f.slice_model,
                "k_quoted_min": f.k_min, "k_quoted_max": f.k_max,
                "strike_quoted_min": f.forward * np.exp(f.k_min), "strike_quoted_max": f.forward * np.exp(f.k_max),
                **{f"svi_{k}": v for k, v in raw.to_dict().items()},
                "essvi_theta": b.theta if b else np.nan, "essvi_psi": b.psi if b else np.nan,
                "essvi_rho": b.rho if b else np.nan,
            })
        cols = ["expiry", "days", "forward", "n_quotes", "n_ask_only", "grade", "atm_vol_%", "rmse_iv_bp",
                "pct_within_ba", "pct_below_ask", "butterfly_free", "note", "slice_model"]
        return pd.DataFrame(rows) if rows else pd.DataFrame(columns=cols)


def _slice_data(md: MarketData) -> list[tuple]:
    out = []
    for exp, g in md.slices():
        b = md.bounds_for(exp)
        out.append((exp, g, SliceData(
            T=float(g["T"].iloc[0]), k=g["k"].to_numpy(), iv=g["iv_mid"].to_numpy(),
            weight=g["weight"].to_numpy(), k_ask=b["k"].to_numpy(dtype=float),
            iv_ask=b["iv_ask"].to_numpy(dtype=float), iv_hi=g["iv_ask"].to_numpy(dtype=float))))
    return out


def fit_smiles(chain: OptionChain, config: Config | None = None,
               previous: "SmileResult | dict | None" = None, stability_weight: float = 0.0) -> SmileResult:
    """Fit the configured model. ``previous`` (eSSVI only) is the last published result for the
    same underlying: it makes the choice of variant sticky (``refine.fit_surface``), and with
    ``stability_weight > 0`` each expiry is pulled toward its previous parameters, so the surface
    does not move on refreshes that bring no new information."""
    config = (config or Config()).validate()
    if isinstance(previous, dict):
        previous = SmileResult.from_dict(previous)
    if previous is not None and previous.underlying and previous.underlying != chain.underlying:
        raise ValueError(f"previous result is for {previous.underlying}, not {chain.underlying}")
    md = build_market_data(chain, config)
    data = _slice_data(md)
    quality = md.quality().set_index("expiry_dt")["grade"]
    model = config.fit.model.lower()

    backbones = [None] * len(data)
    method, streak = "", 0
    if model == "essvi":
        anchors = svi_anchors = None
        if previous is not None and previous.model == "essvi":
            prev_fits = {f.expiry_dt: f for f in previous.fits}
            anchors = [getattr(prev_fits.get(exp), "backbone", None) for exp, _, _ in data]
            svi_anchors = [getattr(prev_fits.get(exp), "params", None) for exp, _, _ in data]
        grades = REFINE_GRADES[config.fit.refine]
        eligible = [str(quality.get(exp, "")) in grades for exp, _, _ in data]
        prev_method = previous.method if previous is not None and previous.model == "essvi" else None
        prev_streak = previous.method_streak if prev_method else 0
        sfits, method, streak = fit_surface([d for _, _, d in data], eligible, config.fit.loss,
                                            config.fit.ask_bounds, anchors, svi_anchors, stability_weight,
                                            prev_method, prev_streak)
        backbones = [s.params for s in sfits]
        params = [s.final for s in sfits]
        notes = ["; ".join(x for x in ("fallback" if s.fallback else "",
                                       "ask bounds applied" if s.ask_bounds_used else "",
                                       "svi refined" if s.refined is not None else "") if x) for s in sfits]
    elif model == "svi":
        params, notes, kept = [], [], []
        for item in data:
            d = item[2]
            if len(d.k) < SVI_MIN_QUOTES:
                continue
            params.append(fit_svi(d.k, d.iv, d.weight, d.T, config.fit.loss))
            notes.append("")
            kept.append(item)
        data = kept
    else:
        raise ValueError(f"unknown fit.model {config.fit.model!r}; choose 'essvi' or 'svi'")

    fits = []
    for (exp, g, d), p, note, bb in zip(data, params, notes, backbones):
        iv_model = p.implied_vol(d.k, d.T)
        inside = (iv_model >= g["iv_bid"].to_numpy() - 1e-12) & (iv_model <= g["iv_ask"].to_numpy() + 1e-12)
        k_grid = np.linspace(min(d.k.min(), -1.0), max(d.k.max(), 1.0), 801)
        below = p.implied_vol(d.k_ask, d.T) <= d.iv_ask + 1e-9 if len(d.k_ask) else np.array([])
        fits.append(SmileFit(
            expiry_dt=exp, T=d.T, forward=float(g["forward"].iloc[0]), params=p, n_quotes=len(g),
            rmse_iv_bp=float(1e4 * np.sqrt(np.mean((iv_model - d.iv) ** 2))),
            pct_within_ba=float(100 * inside.mean()),
            min_g=arbitrage.butterfly_min_g(p)[0] if model == "essvi" else p.min_g(k_grid),
            atm_vol=float(p.implied_vol(0.0, d.T)), n_ask_only=len(d.k_ask),
            pct_below_ask=float(100 * below.mean()) if below.size else np.nan,
            grade=str(quality.get(exp, "")), k_min=float(d.k.min()), k_max=float(d.k.max()),
            df=float(md.forwards[exp].df), forward_method=md.forwards[exp].method,
            note="; ".join(x for x in (note, "above ask" if below.size and not below.all() else "") if x),
            backbone=bb,
        ))

    crossings = ()
    if model == "essvi":  # certified at every k (tails proved), raw SVI and SSVI slices alike
        crossings = tuple(arbitrage.check_surface([f.params for f in fits])["calendar_crossings"])
    else:  # raw SVI slices are independent: check total variance on a fixed grid
        kg = np.linspace(-1.0, 1.0, 401)
        crossings = tuple((i, i + 1) for i, (a, b) in enumerate(zip(fits[:-1], fits[1:]))
                          if np.min(b.params.w(kg) - a.params.w(kg)) < -1e-8)
    return SmileResult(md, fits, model, crossings, method if model == "essvi" else "svi", streak,
                       chain.underlying, chain.valuation_time, float(chain.spot), chain.source)
