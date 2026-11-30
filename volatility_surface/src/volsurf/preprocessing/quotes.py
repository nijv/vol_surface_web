"""From a raw chain to the fit set: one row per (expiry, strike) with log-forward
moneyness, bid/mid/ask implied volatilities and a fit weight.

Every strike is priced as its out-of-the-money option (puts below the forward, calls at or
above it). On illiquid names market makers often bid only the in-the-money side, so the ITM
quote is converted to an OTM-equivalent quote by put-call parity,

    P(K) = C(K) - DF * (F - K),        C(K) = P(K) + DF * (K - F),

and combined with the direct OTM quote by keeping the tightest band (highest bid, lowest ask).
Parity is exact for European options. For American options (single stocks, ETFs) an ITM put
carries an early-exercise premium, so the converted quote can be too high; when the two
bands do not overlap the direct quote wins.

Quotes with an ask but no bid are not fitted (they have no mid) but are returned as upper
bounds: a fair value above the price at which the option can be bought is wrong, and the
eSSVI fit enforces it.
"""
from __future__ import annotations

import dataclasses
import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..black import implied_total_std
from ..config import Config
from ..data.schema import OptionChain
from .american import TREE_STEPS, deamericanize
from .cleaning import CleaningReport, basic_filters
from .forwards import estimate_forwards

log = logging.getLogger(__name__)

JOINT_DF_PASSES = 3   # de-Americanisation: passes that re-estimate DF before it is frozen
COARSE_TOL = 2e-4     # forward move below which the fixed point switches to the accurate trees
                      # (the 101-step fixed point is ~1e-4 from the accurate one on SPY)

# Data-quality grade per expiry: (min two-sided quotes, max median IV spread in vol points).
QUALITY_GRADES = (("high", 8, 0.05), ("medium", 5, 0.15))


@dataclass
class MarketData:
    """Fit-ready market data."""

    chain: OptionChain
    quotes: pd.DataFrame           # two-sided OTM-equivalent quotes with implied vols (the fit set)
    forwards: dict                 # expiry_dt -> ForwardEstimate
    report: CleaningReport
    bounds: pd.DataFrame | None = None  # ask-only quotes: model IV must stay <= iv_ask

    @property
    def expiries(self) -> list:
        return sorted(self.quotes["expiry_dt"].unique())

    def slices(self):
        for exp, g in self.quotes.groupby("expiry_dt", sort=True):
            yield exp, g.sort_values("k")

    def bounds_for(self, expiry_dt) -> pd.DataFrame:
        if self.bounds is None or self.bounds.empty:
            return pd.DataFrame(columns=["k", "iv_ask"])
        return self.bounds[self.bounds["expiry_dt"] == expiry_dt]

    def quality(self) -> pd.DataFrame:
        """One row per expiry: how much the market tells us, and a grade for display.

        ``low`` means the smile is mostly extrapolated from very few or very wide quotes; a
        retail front end should show it as low confidence rather than as a precise curve."""
        rows = []
        for exp, g in self.slices():
            b = self.bounds_for(exp)
            spread = float(np.median(g["iv_ask"] - g["iv_bid"]))
            grade = "low"
            for name, n_min, sp_max in QUALITY_GRADES:
                if len(g) >= n_min and spread <= sp_max:
                    grade = name
                    break
            rows.append({
                "expiry_dt": exp, "n_two_sided": len(g), "n_ask_only": len(b),
                "pct_from_parity": 100.0 * float((g["bid_src"] == "parity").mean()) if "bid_src" in g else 0.0,
                "median_iv_spread": spread, "k_min": float(g["k"].min()), "k_max": float(g["k"].max()),
                "grade": grade,
            })
        return pd.DataFrame(rows)


def otm_only(g: pd.DataFrame, fwd: float) -> pd.DataFrame:
    """Out-of-the-money options only: puts below the forward, calls at/above it."""
    return g[((g["option_type"] == "P") & (g["strike"] < fwd)) | ((g["option_type"] == "C") & (g["strike"] >= fwd))]


def otm_equivalent(g: pd.DataFrame, F: float, DF: float, use_parity: bool = True) -> pd.DataFrame:
    """One OTM-equivalent quote per strike from the direct OTM quote and, through parity,
    the ITM quote at the same strike. Columns: strike, option_type, bid, ask, bid_src."""
    if not use_parity:
        o = otm_only(g, F)
        return o.assign(bid_src=np.where(o["bid"] > 0, "direct", "none"))[
            ["strike", "option_type", "bid", "ask", "bid_src", "open_interest", "volume"]]
    cols = ["strike", "bid", "ask", "open_interest", "volume"]
    m = pd.merge(g.loc[g["option_type"] == "C", cols], g.loc[g["option_type"] == "P", cols],
                 on="strike", how="outer", suffixes=("_c", "_p")).sort_values("strike")
    K = m["strike"].to_numpy(dtype=float)
    otm_is_call = K >= F

    def side(name, call_side):
        c, p = m[f"{name}_c"].to_numpy(dtype=float), m[f"{name}_p"].to_numpy(dtype=float)
        return np.where(call_side, c, p)

    has_d = ~np.isnan(side("ask", otm_is_call))
    has_i = ~np.isnan(side("ask", ~otm_is_call))
    b_d = np.where(has_d, side("bid", otm_is_call), 0.0)
    a_d = np.where(has_d, side("ask", otm_is_call), np.inf)
    intrinsic = DF * np.abs(F - K)   # OTM = ITM - DF * |F - K| for both calls and puts
    bid_i, ask_i = side("bid", ~otm_is_call), side("ask", ~otm_is_call)
    b_s = np.where(has_i & (bid_i > 0), bid_i - intrinsic, 0.0)
    a_s = np.where(has_i, ask_i - intrinsic, np.inf)
    bid, ask = np.maximum(np.maximum(b_d, b_s), 0.0), np.minimum(a_d, a_s)
    # parity inconsistent (early-exercise premium or stale quote): trust the direct quote
    bad = bid > ask
    keep = ~(bad & ~has_d)
    bid, ask = np.where(bad, b_d, bid), np.where(bad, a_d, ask)
    keep &= np.isfinite(ask) & (ask > 0)
    src = np.where(bid <= 0, "none", np.where(bid == b_d, "direct", "parity"))
    out = pd.DataFrame({
        "strike": K, "option_type": np.where(otm_is_call, "C", "P"), "bid": bid, "ask": ask, "bid_src": src,
        "open_interest": np.where(has_d, side("open_interest", otm_is_call), side("open_interest", ~otm_is_call)),
        "volume": np.where(has_d, side("volume", otm_is_call), side("volume", ~otm_is_call)),
    })
    return out[keep].reset_index(drop=True)


def _parity_pair_quotes(q: pd.DataFrame, spot: float, max_pairs: int) -> pd.DataFrame:
    """The quotes at the strikes ``forwards.parity_pairs`` would use (two-sided, call and put)."""
    keep = []
    for _, g in q[q["bid"] > 0].groupby("expiry_dt"):
        both = set(g.loc[g["option_type"] == "C", "strike"]) & set(g.loc[g["option_type"] == "P", "strike"])
        ks = sorted(both, key=lambda K: abs(np.log(K / spot)))[:max_pairs]
        keep.append(g[g["strike"].isin(ks)])
    return pd.concat(keep) if keep else q.iloc[:0]


def build_market_data(chain: OptionChain, config: Config | None = None) -> MarketData:
    config = config or Config()
    ccfg, fit = config.cleaning, config.fit
    report = CleaningReport()

    q = basic_filters(chain, ccfg, report)
    disc = chain.discount_factor if chain.rates is not None else None

    def implied_forwards(frame, discount=disc):
        two = frame[frame["bid"] > 0]
        return estimate_forwards(two, chain.spot, config.forwards, discount) if len(two) else {}

    forwards = implied_forwards(q)
    if config.american.deamericanize and (q["exercise"] == "american").any():
        acfg = config.american
        # The forward implied from American quotes is biased by the early-exercise premium, and the
        # conversion needs the forward: find the fixed point on the parity pairs only (the strikes
        # the forward regression uses), then convert the whole chain once with it.
        pairs = _parity_pair_quotes(q, chain.spot, config.forwards.max_pairs)

        def step(fw, discount, steps=TREE_STEPS):
            conv, _ = deamericanize(pairs, chain.spot, fw, chain.dividends, chain.valuation_time, steps)
            new = {**fw, **implied_forwards(conv, discount)}
            return new, max((abs(new[e].forward / fw[e].forward - 1.0) for e in fw), default=0.0)

        # Re-estimating DF with F (no rate curve) makes the iteration contract slowly (ratio ~0.5
        # on long SPY expiries): a few joint passes settle DF, which is then frozen while F alone
        # converges (ratio ~0.1). With a rate curve DF is fixed throughout.
        # Passes far from the fixed point use a single coarse tree; the last passes and the full
        # conversion use the Richardson pair, so the converged forward is that of the accurate tree.
        coarse = TREE_STEPS[0]
        if disc is None:
            for _ in range(min(JOINT_DF_PASSES, acfg.iterations)):
                forwards, _ = step(forwards, None, coarse)
            frozen = {round(fe.T, 12): fe.df for fe in forwards.values()}

            def disc_frozen(T):
                return frozen.get(round(T, 12))
        else:
            disc_frozen = disc
        # With DF frozen the map contracts linearly and steadily (ratio ~0.16 on SPY), so every
        # second pass is followed by an Aitken extrapolation F + d r / (1 - r), r = d / d_prev, per
        # expiry and only for 0 < r < 0.9. Convergence is judged on the move of a plain pass.
        steps, last = coarse, {}
        for _ in range(acfg.iterations):
            new, moved = step(forwards, disc_frozen, steps)
            if steps == coarse and moved < COARSE_TOL:
                steps, last = TREE_STEPS, {}     # the accurate trees' fixed point is a bit apart
            elif steps == TREE_STEPS and moved < acfg.forward_tol:
                forwards = new
                break
            for e in forwards:
                d = new[e].forward - forwards[e].forward
                if e in last and last[e] != 0.0 and 0.0 < d / last[e] < 0.9:
                    r = d / last[e]
                    new[e] = dataclasses.replace(new[e], forward=new[e].forward + d * r / (1.0 - r))
                    last.pop(e)
                else:
                    last[e] = d
            forwards = new
        else:
            log.warning("forward / de-Americanisation fixed point not reached to %.1e for %s (last move %.1e)",
                        acfg.forward_tol, chain.underlying, moved)
        q, counts = deamericanize(q, chain.spot, forwards, chain.dividends, chain.valuation_time,
                                  max_std_moneyness=ccfg.max_std_moneyness)
        forwards = {**forwards, **implied_forwards(q, disc_frozen)}
        report.drop("far_wing", counts["far_wing"])
        report.drop("american_not_invertible", counts["not_invertible"])

    fit_frames, bound_frames = [], []
    for exp, g in q.groupby("expiry_dt", sort=True):
        if exp not in forwards:
            report.drop("no_forward", len(g))
            continue
        fe = forwards[exp]
        # Parity conversion is only as good as the forward: with no usable put/call pairs the
        # forward is an assumed carry, and converted ITM quotes would be noise.
        use_parity = ccfg.use_itm_via_parity and fe.method != "fallback_carry"
        s = otm_equivalent(g, fe.forward, fe.df, use_parity)
        report.drop("itm_merged_into_otm", len(g) - len(s))
        if s.empty:
            continue
        norm = fe.df * fe.forward  # prices / (DF * F) are the normalised prices the solver wants
        k = np.log(s["strike"].to_numpy() / fe.forward)
        is_call = (s["option_type"] == "C").to_numpy()
        sqrtT = np.sqrt(fe.T)
        mid = 0.5 * (s["bid"] + s["ask"])
        s = s.assign(
            expiry=g["expiry"].iloc[0], expiry_dt=exp, T=fe.T, k=k, forward=fe.forward, df=fe.df,
            mid=mid, spread=s["ask"] - s["bid"],
            iv_mid=implied_total_std(k, mid.to_numpy() / norm, is_call) / sqrtT,
            iv_bid=implied_total_std(k, s["bid"].to_numpy() / norm, is_call) / sqrtT,
            iv_ask=implied_total_std(k, s["ask"].to_numpy() / norm, is_call) / sqrtT,
        )
        # A bid below the no-arbitrage floor has no implied vol. It is uninformative (often a
        # parity-converted ITM bid on a stale or mis-estimated forward), so such a quote is used
        # like a zero-bid quote: its ask is an upper bound, it is not fitted.
        ok_bid = (s["bid"] > 0) & np.isfinite(s["iv_bid"])
        two = s[ok_bid & np.isfinite(s["iv_mid"]) & np.isfinite(s["iv_ask"])]
        one = s[~ok_bid & np.isfinite(s["iv_ask"])]
        report.drop("iv_not_invertible", len(s) - len(two) - len(one))
        if two.empty:
            report.drop("expiry_no_two_sided", len(one))
            continue

        # Keep a window of +-n standard deviations around the money.
        atm_iv = float(np.interp(0.0, two["k"], two["iv_mid"]))
        win = ccfg.max_std_moneyness * atm_iv * sqrtT
        report.drop("far_wing", int((np.abs(two["k"]) > win).sum() + (np.abs(one["k"]) > win).sum()))
        two, one = two[np.abs(two["k"]) <= win], one[np.abs(one["k"]) <= win]
        if len(two) < ccfg.min_quotes_per_expiry:
            report.drop("expiry_too_few_quotes", len(two) + len(one))
            continue
        # Weight = 1 / IV spread: a residual of +-0.5 means the model sits on the bid or ask.
        spread = np.maximum(two["iv_ask"] - two["iv_bid"], fit.min_iv_spread)
        fit_frames.append(two.assign(weight=1.0 / spread))
        bound_frames.append(one)

    if not fit_frames:
        raise ValueError("no expiry has enough two-sided quotes; check the data / cleaning config")
    cols = ["expiry", "expiry_dt", "T", "strike", "option_type", "k", "bid", "ask", "mid", "spread",
            "iv_bid", "iv_mid", "iv_ask", "forward", "df", "weight", "bid_src", "volume", "open_interest"]
    out = pd.concat(fit_frames, ignore_index=True)
    out = out[[c for c in cols if c in out.columns]]
    bounds = pd.concat(bound_frames, ignore_index=True) if bound_frames else pd.DataFrame(columns=cols)
    bounds = bounds[[c for c in cols if c in bounds.columns and c != "weight"]]
    report.n_output, report.n_bounds = len(out), len(bounds)
    return MarketData(chain, out, {e: forwards[e] for e in out["expiry_dt"].unique()}, report, bounds)
