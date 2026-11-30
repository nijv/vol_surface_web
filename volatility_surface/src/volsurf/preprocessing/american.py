"""De-Americanisation: convert American option quotes into European-equivalent quotes.

Single stocks and ETFs have American exercise; the smile models (Black-76 on the forward) are
European. An American price is the European price plus an early-exercise premium (EEP). For each
quote we find the volatility sigma* at which the American price equals the quote and replace
the quote by the European Black-76 price at sigma*:

    A(sigma*) = quote,       quote_euro = Black76(F, K, T, sigma*, DF).

Tree. The American price comes from a Leisen-Reimer binomial tree (Leisen & Reimer 1996; odd
number of steps, Peizer-Pratt inversion), whose European price converges smoothly in the number
of steps. The EEP is taken as American minus European *on the same tree* (control variate, Hull &
White 1988), so the tree's discretisation error cancels to first order:

    EEP(sigma) = A_tree(sigma) - E_tree(sigma),   A(sigma) ~ Black76(sigma) + EEP(sigma).

sigma* solves A(sigma) = quote by bracketed regula falsi (Illinois variant). A is increasing in
sigma, so the root is unique; the European implied vol of the quote is an upper end (there
A - quote = EEP >= 0) and a near-zero vol a lower end (if A - quote > 0 there, no vol reproduces
the quote: it is not attainable and returned as NaN, like a quote below its exercise value).
A plain fixed point sigma <- IV(quote - EEP(sigma)) contracts at rate |dEEP/dsigma| / vega, which
tends to 1 deep in the money: it stalled there, so it is only used as a first probe. Quotes whose
conversion is ill-conditioned (American vega below MIN_VEGA_RATIO of the European vega, e.g. a
deep ITM put on its exercise boundary, whose price says nothing about volatility) are NaN too.

Dividends and carry. Discrete cash dividends use the escrowed-dividend model: the tree is built
on S* = S - PV(dividends paid before expiry), and at a node at time t the stock is S*_t plus the
PV at t of the dividends still to be paid before expiry. The forward is then
F = S* e^{(r - q) T}. The residual continuous yield q (borrow cost, unknown dividends) is set so
that F equals the forward implied from put-call parity, so the conversion is consistent with the
forward the surface is fitted on. Without a dividend schedule all carry goes into q, which treats
dividends as continuous (early exercise of calls before an ex-date is then not captured).
"""
from __future__ import annotations

import numba
import numpy as np
import pandas as pd

from ..black import implied_total_std, normalized_call
from .clock import year_fraction

# Leisen-Reimer trees need an odd number of steps. The EEP error is first order in 1/n, so it is
# extrapolated from two trees (Richardson): (n2 EEP_n2 - n1 EEP_n1) / (n2 - n1). Against a
# 40,000-step reference the error is ~1e-4 to 1e-3 on a 100 stock (ATM to deep ITM), i.e. well
# under 0.01 vol points; with discrete dividends (exercise dates fall between nodes) ~2e-3.
TREE_STEPS = (101, 203)
MAX_ITER = 60
TOL = 1e-9          # bracket width on sigma
PRICE_TOL = 1e-10   # |A(sigma) - quote| relative to DF * F (a 1-cent tick on a 600 stock is 1.7e-5)
MIN_VEGA_RATIO = 0.25  # reject quotes whose American vega is below this share of the European one


def _pp_inversion(z, n: int):
    """Peizer-Pratt method-2 inversion h(z) used by Leisen-Reimer."""
    a = z / (n + 1.0 / 3.0 + 0.1 / (n + 1.0))
    return 0.5 + np.sign(z) * 0.5 * np.sqrt(1.0 - np.exp(-a * a * (n + 1.0 / 6.0)))


def _pv_remaining(div_t: np.ndarray, div_amt: np.ndarray, t: float, T: float, r: float) -> float:
    """PV at time t of the dividends paid in (t, T]."""
    m = (div_t > t) & (div_t <= T)
    return float(np.sum(div_amt[m] * np.exp(-r * (div_t[m] - t))))


def eep_tree(S_star: float, K: np.ndarray, T: float, r: float, q: float, sigma: np.ndarray,
             is_call: np.ndarray, div_t: np.ndarray, div_amt: np.ndarray, n: int = TREE_STEPS) -> np.ndarray:
    """Early-exercise premium A_tree - E_tree for each (K, sigma, is_call), discounted to today."""
    K, sigma = np.asarray(K, dtype=float), np.asarray(sigma, dtype=float)
    is_call = np.asarray(is_call, dtype=bool)
    if not len(K):
        return np.zeros(0)
    dt = T / n
    pv = np.array([_pv_remaining(div_t, div_amt, i * dt, T, r) for i in range(n)])
    return _eep_tree_kernel(float(S_star), K, float(T), float(r), float(q), sigma, is_call, pv, int(n))


@numba.njit(parallel=True, cache=True, fastmath=False)
def _eep_tree_kernel(S_star, K, T, r, q, sigma, is_call, pv, n):  # pragma: no cover - compiled
    """Compiled tree: the same arithmetic as _eep_tree_numpy, one tree per quote, in place.
    ``pv[i]`` is the PV at step i of the dividends still to be paid before expiry.
    fastmath stays off: IEEE semantics, so results match the numpy reference to rounding."""
    m = len(K)
    out = np.empty(m)
    dt = T / n
    disc = np.exp(-r * dt)
    growth = np.exp((r - q) * dt)
    c = n + 1.0 / 3.0 + 0.1 / (n + 1.0)
    e = n + 1.0 / 6.0
    for a in numba.prange(m):
        sq = sigma[a] * np.sqrt(T)
        d1 = (np.log(S_star / K[a]) + (r - q + 0.5 * sigma[a] ** 2) * T) / sq
        d2 = d1 - sq
        z2, z1 = d2 / c, d1 / c
        p = 0.5 + np.sign(d2) * 0.5 * np.sqrt(1.0 - np.exp(-z2 * z2 * e))
        pp = 0.5 + np.sign(d1) * 0.5 * np.sqrt(1.0 - np.exp(-z1 * z1 * e))
        p = min(max(p, 1e-12), 1.0 - 1e-12)
        pp = min(max(pp, 1e-12), 1.0 - 1e-12)
        u = growth * pp / p
        d = (growth - p * u) / (1.0 - p)
        lu, ld, inv_d = np.log(u), np.log(d), 1.0 / d
        sign = 1.0 if is_call[a] else -1.0
        euro = np.empty(n + 1)
        amer = np.empty(n + 1)
        s = np.empty(n + 1)
        for j in range(n + 1):
            s[j] = S_star * np.exp(j * lu + (n - j) * ld)
            v = sign * (s[j] - K[a])
            euro[j] = v if (v > 0.0 or v != v) else 0.0      # NaN propagates, as np.maximum
            amer[j] = euro[j]
        for i in range(n - 1, -1, -1):
            for j in range(i + 1):
                euro[j] = disc * (p * euro[j + 1] + (1.0 - p) * euro[j])
                cont = disc * (p * amer[j + 1] + (1.0 - p) * amer[j])
                s[j] = s[j] * inv_d
                ex = sign * (s[j] + pv[i] - K[a])
                amer[j] = cont if (cont >= ex or cont != cont) else ex
        out[a] = amer[0] - euro[0]
    return out


def _eep_tree_numpy(S_star, K, T, r, q, sigma, is_call, div_t, div_amt, n):
    """Reference implementation in numpy (kept for the equivalence test of the compiled kernel)."""
    with np.errstate(all="ignore"):
        return _eep_tree_numpy_impl(S_star, np.asarray(K, float), T, r, q, np.asarray(sigma, float),
                                    np.asarray(is_call, bool), div_t, div_amt, n)


def _eep_tree_numpy_impl(S_star, K, T, r, q, sigma, is_call, div_t, div_amt, n):
    dt = T / n
    sq = sigma * np.sqrt(T)
    d1 = (np.log(S_star / K) + (r - q + 0.5 * sigma**2) * T) / sq
    d2 = d1 - sq
    # |d| large (tiny vol, far strike): h(d) rounds to 0 or 1 and u, d blow up; keep them finite
    p = np.clip(_pp_inversion(d2, n), 1e-12, 1.0 - 1e-12)
    pp = np.clip(_pp_inversion(d1, n), 1e-12, 1.0 - 1e-12)
    growth = np.exp((r - q) * dt)
    u = growth * pp / p
    d = (growth - p * u) / (1.0 - p)
    disc = np.exp(-r * dt)
    lu, ld = np.log(u)[:, None], np.log(d)[:, None]
    sign = np.where(is_call, 1.0, -1.0)[:, None]
    Kc = K[:, None]

    j = np.arange(n + 1)[None, :]
    s_star = S_star * np.exp(j * lu + (n - j) * ld)       # escrowed price; no dividend left at expiry
    euro = np.maximum(sign * (s_star - Kc), 0.0)
    amer = euro.copy()
    pc, qc = p[:, None], 1.0 - p[:, None]
    inv_d = 1.0 / d[:, None]
    for i in range(n - 1, -1, -1):
        euro = disc * (pc * euro[:, 1:i + 2] + qc * euro[:, :i + 1])
        amer = disc * (pc * amer[:, 1:i + 2] + qc * amer[:, :i + 1])
        s_star = s_star[:, :i + 1] * inv_d                # S* u^j d^(i-j) = (S* u^j d^(i+1-j)) / d
        stock = s_star + _pv_remaining(div_t, div_amt, i * dt, T, r)
        amer = np.maximum(amer, sign * (stock - Kc))
    return (amer - euro)[:, 0]


def eep(S_star, K, T, r, q, sigma, is_call, div_t, div_amt, steps=TREE_STEPS) -> np.ndarray:
    """Early-exercise premium, Richardson-extrapolated over the tree sizes in ``steps``.

    Exactly 0 for calls when no dividend is paid before expiry and r >= 0, q <= 0: such a call
    is never exercised early (Merton 1973), so no tree is built for it."""
    is_call = np.asarray(is_call, dtype=bool)
    out = np.zeros(len(np.atleast_1d(K)))
    need = ~is_call if (len(div_t) == 0 and r >= 0 and q <= 0) else np.ones(len(out), dtype=bool)
    if not need.any():
        return out
    K, sigma = np.asarray(K, dtype=float)[need], np.asarray(sigma, dtype=float)[need]
    out[need] = _eep(S_star, K, T, r, q, sigma, is_call[need], div_t, div_amt, steps)
    return out


def _eep(S_star, K, T, r, q, sigma, is_call, div_t, div_amt, steps) -> np.ndarray:
    if isinstance(steps, int):
        return eep_tree(S_star, K, T, r, q, sigma, is_call, div_t, div_amt, steps)
    n1, n2 = steps
    e1 = eep_tree(S_star, K, T, r, q, sigma, is_call, div_t, div_amt, n1)
    e2 = eep_tree(S_star, K, T, r, q, sigma, is_call, div_t, div_amt, n2)
    return np.maximum((n2 * e2 - n1 * e1) / (n2 - n1), 0.0)   # a premium is never negative


def european_equivalent(price: np.ndarray, K: np.ndarray, is_call: np.ndarray, S: float, F: float,
                        DF: float, T: float, div_t=(), div_amt=(), steps=TREE_STEPS,
                        tol: float = TOL, max_iter: int = MAX_ITER) -> np.ndarray:
    """European-equivalent prices of American quotes (NaN where not attainable or not converged).

    ``F`` and ``DF`` are the forward and discount factor of the expiry, ``div_t`` / ``div_amt``
    the times (years from now) and cash amounts of the dividends paid before expiry."""
    price, K = np.asarray(price, dtype=float), np.asarray(K, dtype=float)
    is_call = np.asarray(is_call, dtype=bool)
    div_t, div_amt = np.asarray(div_t, dtype=float), np.asarray(div_amt, dtype=float)
    out = np.full(price.shape, np.nan)
    if not (T > 0 and F > 0 and DF > 0 and S > 0):
        return out
    r = -np.log(DF) / T
    S_star = S - _pv_remaining(div_t, div_amt, 0.0, T, r)
    if S_star <= 0:
        return out
    q = r - np.log(F / S_star) / T                      # residual carry that reproduces F
    norm = DF * F
    k = np.log(K / F)
    # An American quote below immediate exercise value is not a price (stale or mis-recorded).
    exercisable = np.where(is_call, S - K, K - S)
    ok = np.isfinite(price) & (price > 0) & (price > exercisable)
    if not ok.any():
        return out
    idx = np.where(ok)[0]
    m = len(idx)
    Ki, ki, ci, pi = K[idx], k[idx], is_call[idx], price[idx]
    sqT = np.sqrt(T)

    def f(sig, sel):
        """A(sigma) - price for the quotes in sel (A = Black76 + EEP), and the EEP."""
        e = eep(S_star, Ki[sel], T, r, q, sig, ci[sel], div_t, div_amt, steps)
        c = normalized_call(ki[sel], sig**2 * T)
        bl = norm * np.where(ci[sel], c, c - (1.0 - np.exp(ki[sel])))
        return bl + e - pi[sel], e

    # Bracket. A is increasing in sigma, so the root is unique. At the European implied vol of the
    # quote A - price = EEP >= 0 (upper end); at a near-zero vol A - price must be <= 0, otherwise
    # no vol reproduces the price (lower end). The fixed-point step sigma = IV(price - EEP(s_hi))
    # usually lands next to the root and tightens one end.
    s_hi = implied_total_std(ki, pi / norm, ci) / sqT
    alive = np.isfinite(s_hi)
    s_hi = np.where(alive, s_hi, 1.0)
    f_hi, e_hi = f(s_hi, np.arange(m))
    s_lo, f_lo = np.full(m, np.nan), np.full(m, np.nan)
    s_fp = implied_total_std(ki, (pi - e_hi) / norm, ci) / sqT
    probe = alive & np.isfinite(s_fp) & (s_fp < s_hi) & (f_hi > PRICE_TOL * norm)
    if probe.any():
        pw = np.where(probe)[0]
        fp, _ = f(s_fp[pw], pw)
        up = fp > 0
        s_hi[pw[up]], f_hi[pw[up]] = s_fp[pw[up]], fp[up]
        s_lo[pw[~up]], f_lo[pw[~up]] = s_fp[pw[~up]], fp[~up]
    need_lo = alive & ~np.isfinite(s_lo) & (f_hi > PRICE_TOL * norm)
    for frac in (0.05, 1e-3):                    # lower end only where the probe did not give one
        w = np.where(need_lo)[0]
        if not len(w):
            break
        s_lo[w] = frac * s_hi[w]
        f_lo[w], _ = f(s_lo[w], w)
        need_lo[w[f_lo[w] <= 0.0]] = False
    alive &= ~need_lo                            # A > quote even at a near-zero vol: not attainable
    sig = np.where(f_hi <= PRICE_TOL * norm, s_hi, np.nan)    # EEP ~ 0: the European IV is the answer
    done = ~alive | np.isfinite(sig)
    side = np.zeros(m)                                     # Illinois: which end was kept last time
    for _ in range(max_iter):
        a = np.where(~done)[0]
        if not len(a):
            break
        s_new = s_hi[a] - f_hi[a] * (s_hi[a] - s_lo[a]) / (f_hi[a] - f_lo[a])
        s_new = np.where(np.isfinite(s_new) & (s_new > s_lo[a]) & (s_new < s_hi[a]), s_new,
                         0.5 * (s_lo[a] + s_hi[a]))
        fn, _ = f(s_new, a)
        hit = (np.abs(fn) <= PRICE_TOL * norm) | (s_hi[a] - s_lo[a] < tol)
        sig[a[hit]] = s_new[hit]
        done[a[hit]] = True
        upper = fn > 0
        # replace the end on the same side; halve the other end's value if it was kept twice
        hi_keep = upper & ~hit
        lo_keep = ~upper & ~hit
        s_hi[a[hi_keep]], f_hi[a[hi_keep]] = s_new[hi_keep], fn[hi_keep]
        s_lo[a[lo_keep]], f_lo[a[lo_keep]] = s_new[lo_keep], fn[lo_keep]
        f_lo[a[hi_keep & (side[a] > 0)]] *= 0.5
        f_hi[a[lo_keep & (side[a] < 0)]] *= 0.5
        side[a] = np.where(hi_keep, 1.0, np.where(lo_keep, -1.0, 0.0))
    # Conditioning. Deep in the money A can be flat in sigma (the option sits on the exercise
    # boundary): the quote then carries no volatility information and its "solution" is arbitrary.
    # A quote error dA maps to dE = (vega_E / vega_A) dA in the European price, so quotes with
    # vega_A < MIN_VEGA_RATIO vega_E are rejected.
    # The American vega must be measured at the root (a slope over a wider interval misses a flat
    # stretch around it): one-sided difference, A(sigma*) - quote ~ 0 being known. Quotes with no
    # early-exercise premium have vega_A = vega_E and are skipped.
    w = np.where(np.isfinite(sig) & (f_hi > PRICE_TOL * norm))[0]
    if len(w):
        h = 1e-3 * sig[w]
        vega_a = f(sig[w] + h, w)[0] / h
        d1 = -ki[w] / (sig[w] * sqT) + 0.5 * sig[w] * sqT
        vega_e = norm * np.exp(-0.5 * d1 * d1) / np.sqrt(2.0 * np.pi) * sqT
        sig[w[~(vega_a >= MIN_VEGA_RATIO * vega_e)]] = np.nan
    s = sig
    good = np.isfinite(s)
    euro = normalized_call(k[idx[good]], s[good] ** 2 * T)
    euro = np.where(is_call[idx[good]], euro, euro - (1.0 - np.exp(k[idx[good]])))
    out[idx[good]] = norm * euro
    return out


def deamericanize(q, spot: float, forwards: dict, dividends=None, valuation_time=None,
                  steps=TREE_STEPS, max_std_moneyness: float | None = None):
    """Replace the bid/ask of American quotes by European-equivalent bid/ask, per expiry.

    ``q`` is a cleaned quote frame (expiry_dt, T, strike, option_type, bid, ask, exercise);
    ``forwards`` maps expiry_dt to a ForwardEstimate. Returns (frame, counts): a bid that has no
    European equivalent becomes 0 (the quote is then used as an ask-only bound); a quote whose ask
    has none is dropped (counts["not_invertible"]). The original prices are kept as
    bid_american / ask_american.

    ``max_std_moneyness`` (the fit window) skips the conversion of quotes beyond 1.25 times the
    window |k| <= n sigma_atm sqrt(T): they are dropped from the result (counts["far_wing"]), as the
    fit would drop them."""
    out = q.copy()
    out["bid_american"], out["ask_american"] = out["bid"], out["ask"]
    am = (out["exercise"] == "american").to_numpy()
    if not am.any():
        return out, {"far_wing": 0, "not_invertible": 0}
    div_times = div_amts = np.array([])
    if dividends is not None and len(dividends):
        ex = pd.to_datetime(dividends["ex_date"])
        ex = ex.dt.tz_localize("America/New_York") if ex.dt.tz is None else ex
        ex = ex.dt.normalize() + pd.Timedelta(hours=9, minutes=30)   # ex from the open
        div_times = np.asarray(year_fraction(valuation_time, ex), dtype=float)
        div_amts = dividends["amount"].to_numpy(dtype=float)
        keep = div_times > 0
        div_times, div_amts = div_times[keep], div_amts[keep]
    drop = np.zeros(len(out), dtype=bool)
    far_drop = np.zeros(len(out), dtype=bool)
    converted = np.zeros(len(out), dtype=bool)
    for exp, idx in out[am].groupby("expiry_dt").groups.items():
        fe = forwards.get(exp)
        if fe is None:   # no forward: the expiry is dropped downstream; leave it untouched
            continue
        g = out.loc[idx]
        K = g["strike"].to_numpy(dtype=float)
        is_call = (g["option_type"] == "C").to_numpy()
        if max_std_moneyness is not None:
            k = np.log(K / fe.forward)
            mid = 0.5 * (g["bid"] + g["ask"]).to_numpy(dtype=float)
            otm = np.where(is_call, k >= 0, k < 0)
            iv = implied_total_std(k, mid / (fe.df * fe.forward), is_call) / np.sqrt(fe.T)
            near = otm & np.isfinite(iv)
            if near.any():
                atm = float(iv[near][np.argmin(np.abs(k[near]))])
                far = np.abs(k) > 1.25 * max_std_moneyness * atm * np.sqrt(fe.T)
                if far.any():
                    far_drop[out.index.get_indexer(idx[far])] = True
                    idx, g, K, is_call = idx[~far], g[~far], K[~far], is_call[~far]
        m = div_times <= fe.T
        n_q = len(K)
        both = european_equivalent(np.concatenate([g["bid"].to_numpy(dtype=float), g["ask"].to_numpy(dtype=float)]),
                                   np.tile(K, 2), np.tile(is_call, 2), spot, fe.forward, fe.df, fe.T,
                                   div_times[m], div_amts[m], steps)
        bid = np.where(np.isfinite(both[:n_q]), both[:n_q], 0.0)
        ask = both[n_q:]
        out.loc[idx, "bid"] = bid
        out.loc[idx, "ask"] = ask
        pos = out.index.get_indexer(idx)
        drop[pos] = ~np.isfinite(ask) | (bid > ask)
        converted[pos] = True
    out.loc[converted, "exercise"] = "european"
    out["mid"] = 0.5 * (out["bid"] + out["ask"])   # derived columns must follow the new prices
    out["spread"] = out["ask"] - out["bid"]
    counts = {"far_wing": int(far_drop.sum()), "not_invertible": int((drop & ~far_drop).sum())}
    return out[~(drop | far_drop)], counts
