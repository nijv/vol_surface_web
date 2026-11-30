"""Refinement of liquid eSSVI slices into free raw SVI slices (Gatheral & Jacquier 2014, sec. 5).

An eSSVI slice has 3 parameters; on liquid indices that is too rigid to price the quotes inside
bid-ask. Here each eligible slice is refitted as a 5-parameter raw SVI smile, starting from the
eSSVI slice, under constraints that keep the *whole surface* free of static arbitrage:

* butterfly: Lee's bound on both wing slopes, w > 0 and g >= 0 (on a grid in the optimiser;
  certified on every real k afterwards by ``arbitrage.butterfly_min_g``);
* calendar: the slice stays above the final slice before it, on a grid and in both wing slopes
  (certified afterwards by ``arbitrage.calendar_gap``); ``_refine_slice`` can also bound it from
  above by the next slice;
* ask-only quotes the eSSVI slice priced at or below the ask stay at or below it.

The refinement runs inside the eSSVI pass (``essvi.fit_essvi(refine=make_refiner(...))``):
expiry i is first fitted as an eSSVI slice above the final slice i-1, then refined above that
same slice, and expiry i+1 is fitted above the result. Bounding a refined slice from above by
the *eSSVI* slice after it instead would pin its shape to the backbone: on SPX, with expiries a
day apart and eSSVI wings that misfit, that left almost no room to improve.

Invariant: the surface is arbitrage free after every step. The incumbent (eSSVI) slice is
feasible, and a candidate replaces it only if every certificate passes and the fit improves.
"""
from __future__ import annotations

import logging

import numpy as np
from scipy.optimize import minimize

from .arbitrage import LEE_MARGIN, as_raw, butterfly_min_g, calendar_gap
from .essvi import RHO_MAX, SliceData, fit_essvi
from .svi import SVIRaw

log = logging.getLogger(__name__)

MIN_REFINE_QUOTES = 8        # 5 free parameters need clearly more quotes than that
MIN_IMPROVEMENT = 1e-3       # relative fit-cost decrease required to replace the incumbent
SHRINK_STEPS = (0.75, 0.5, 0.25)
CUT_ROUNDS = 6               # cutting-plane rounds per start


def _rho(r, loss: str) -> float:
    return float(np.sum(2.0 * (np.sqrt(1.0 + r * r) - 1.0)) if loss == "soft_l1" else np.sum(r * r))


def _cost(p, d: SliceData, loss: str, anchor_x=None, x=None, stability_weight: float = 0.0) -> float:
    f = _rho(d.weight * (p.implied_vol(d.k, d.T) - d.iv), loss)
    if anchor_x is not None and stability_weight > 0:
        f += stability_weight * len(d.k) * float(np.sum((x - anchor_x) ** 2))
    return f if np.isfinite(f) else 1e12


def _pack(p: SVIRaw, th: float) -> np.ndarray:
    return np.array([p.a / th, np.log(p.b), np.arctanh(np.clip(p.rho / RHO_MAX, -0.999999, 0.999999)),
                     p.m, np.log(p.sigma)])


def _unpack(x, th: float) -> SVIRaw:
    lb, ls = np.clip(x[1], -40.0, 5.0), np.clip(x[4], -40.0, 5.0)
    return SVIRaw(float(x[0] * th), float(np.exp(lb)), float(RHO_MAX * np.tanh(x[2])), float(x[3]), float(np.exp(ls)))


def _slopes(p: SVIRaw):
    return p.b * (1 + p.rho), p.b * (1 - p.rho)


# ----------------------------------------------------------------------------- analytic Jacobians
# Parameters P = (a, b, rho, m, sigma); optimiser coordinates x = (a/th, log b, atanh(rho/RHO_MAX),
# m, log sigma), so dP/dx is diagonal (_dp_dx). With X = k - m, R = sqrt(X^2 + sigma^2):
#   w   = a + b (rho X + R)    dw/dP   = (1, rho X + R, b X, -b (rho + X/R), b sigma / R)
#   w'  = b (rho + X / R)      dw'/dP  = (0, rho + X/R, b, -b sigma^2/R^3, -b X sigma / R^3)
#   w'' = b sigma^2 / R^3      dw''/dP = (0, sigma^2/R^3, 0, 3 b sigma^2 X / R^5,
#                                          b (2 sigma / R^3 - 3 sigma^3 / R^5))
# and with u = 1 - k w' / (2w), g = u^2 - w'^2/4 (1/w + 1/4) + w''/2:
#   dg/dw = u k w' / w^2 + w'^2 / (4 w^2),   dg/dw' = -u k / w - w'/2 (1/w + 1/4),   dg/dw'' = 1/2.
def _dp_dx(x, th: float) -> np.ndarray:
    t = np.tanh(x[2])
    db = np.exp(x[1]) if -40.0 < x[1] < 5.0 else 0.0     # _unpack clips log b and log sigma
    ds = np.exp(x[4]) if -40.0 < x[4] < 5.0 else 0.0
    return np.array([th, db, RHO_MAX * (1.0 - t * t), 1.0, ds])


def _w_jac(p: SVIRaw, k):
    X = np.asarray(k, dtype=float) - p.m
    R = np.sqrt(X * X + p.sigma**2)
    w = p.a + p.b * (p.rho * X + R)
    return w, np.column_stack([np.ones_like(X), p.rho * X + R, p.b * X, -p.b * (p.rho + X / R), p.b * p.sigma / R])


def _g_jac(p: SVIRaw, k):
    k = np.asarray(k, dtype=float)
    X = k - p.m
    R2 = X * X + p.sigma**2
    R = np.sqrt(R2)
    R3, R5 = R2 * R, R2 * R2 * R
    b, rho, s = p.b, p.rho, p.sigma
    w = p.a + b * (rho * X + R)
    w1 = b * (rho + X / R)
    w2 = b * s * s / R3
    one = np.ones_like(X)
    Dw = np.column_stack([one, rho * X + R, b * X, -b * (rho + X / R), b * s / R])
    Dw1 = np.column_stack([0 * one, rho + X / R, b * one, -b * s * s / R3, -b * X * s / R3])
    Dw2 = np.column_stack([0 * one, s * s / R3, 0 * one, 3 * b * s * s * X / R5, b * (2 * s / R3 - 3 * s**3 / R5)])
    u = 1.0 - k * w1 / (2.0 * w)
    g = u * u - 0.25 * w1 * w1 * (1.0 / w + 0.25) + 0.5 * w2
    gw = u * k * w1 / (w * w) + w1 * w1 / (4.0 * w * w)
    gw1 = -u * k / w - 0.5 * w1 * (1.0 / w + 0.25)
    return g, gw[:, None] * Dw + gw1[:, None] * Dw1 + 0.5 * Dw2


def _slopes_jac(p: SVIRaw) -> np.ndarray:
    """d(right slope, left slope)/dP."""
    return np.array([[0.0, 1 + p.rho, p.b, 0.0, 0.0], [0.0, 1 - p.rho, -p.b, 0.0, 0.0]])


def _drho(r, loss: str):
    return 2.0 * r / np.sqrt(1.0 + r * r) if loss == "soft_l1" else 2.0 * r


def _cost_grad(p: SVIRaw, d: SliceData, loss: str, anchor_x, x, stability_weight: float,
               th: float) -> np.ndarray:
    """Gradient of _cost in x."""
    w, Dw = _w_jac(p, d.k)
    sw = np.sqrt(np.maximum(w, 1e-300) * d.T)
    r = d.weight * (np.sqrt(np.maximum(w, 0.0) / d.T) - d.iv)
    gP = ((_drho(r, loss) * d.weight / (2.0 * sw))[:, None] * Dw).sum(axis=0)
    gx = gP * _dp_dx(x, th)
    if anchor_x is not None and stability_weight > 0:
        gx = gx + 2.0 * stability_weight * len(d.k) * (x - anchor_x)
    return np.nan_to_num(gx)


def _finite(c):
    return np.nan_to_num(np.asarray(c, dtype=float), nan=-1.0, posinf=1e6, neginf=-1e6)


def _violations(p: SVIRaw, lo, hi, d: SliceData, ask_idx) -> list[float] | None:
    """[] if every certificate passes, else the k values where one fails (None: a failure with no
    location, e.g. Lee's bound or a wing slope)."""
    out = []
    for gap, k in [butterfly_min_g(p)] + ([calendar_gap(lo, p)] if lo is not None else []) + \
            ([calendar_gap(p, hi)] if hi is not None else []):
        if gap < 0:
            if not np.isfinite(k):
                return None
            out.append(float(k))
    if len(ask_idx) and np.any(p.implied_vol(d.k_ask[ask_idx], d.T) > d.iv_ask[ask_idx] + 1e-12):
        return None
    return out


def _refine_slice(d: SliceData, inc, lo, hi, loss: str, anchor: SVIRaw | None, stability_weight: float,
                  slope_cap: tuple[float, float] | None = None, extra_starts=(), outer_cap=None):
    """Best verified raw SVI slice for d between lo and hi, or None if none beats the incumbent.
    ``slope_cap`` = (right, left) upper bounds on the wing slopes and ``outer_cap`` a slice the
    smile must stay below outside the quoted strikes (regularisers, see make_refiner)."""
    p0 = as_raw(inc)
    th = float(p0.w(0.0))
    x_inc = _pack(p0, th)
    x_anchor = _pack(anchor, th) if anchor is not None else None
    kmax = max(1.0, 3.0 * float(np.max(np.abs(d.k))))
    # coarse on purpose: the cutting planes add every k where a certificate fails
    kg = np.unique(np.concatenate([np.linspace(-kmax, kmax, 81), np.linspace(d.k.min(), d.k.max(), 41)]))
    # ask-only quotes the incumbent respects must stay respected
    ask_idx = np.where(inc.implied_vol(d.k_ask, d.T) <= d.iv_ask + 1e-12)[0] if len(d.k_ask) else np.array([], int)
    w_ask = d.iv_ask[ask_idx] ** 2 * d.T
    lo_r, hi_r = (as_raw(lo) if lo is not None else None), (as_raw(hi) if hi is not None else None)
    if outer_cap is not None:
        outer_cap = as_raw(outer_cap)
        k_out = kg[(kg < d.k.min()) | (kg > d.k.max())]

    def obj(x):
        return _cost(_unpack(x, th), d, loss, x_anchor, x, stability_weight)

    def obj_jac(x):
        return _cost_grad(_unpack(x, th), d, loss, x_anchor, x, stability_weight, th)

    @np.errstate(all="ignore")
    def cons(x, state):
        kg = state["kg"]
        p = _unpack(x, th)
        sr, sl = _slopes(p)
        lim = 2.0 * (1.0 - LEE_MARGIN)
        c = [np.array([lim - sr, lim - sl, (p.min_variance - 1e-6 * th) / th]), p.g(kg)]
        if lo_r is not None:
            lr, ll = _slopes(lo_r)
            c += [(p.w(kg) - lo_r.w(kg)) / th, np.array([sr - lr, sl - ll])]
        if hi_r is not None:
            hr, hl = _slopes(hi_r)
            c += [(hi_r.w(kg) - p.w(kg)) / th, np.array([hr - sr, hl - sl])]
        if len(ask_idx):
            c.append((w_ask - p.w(d.k_ask[ask_idx])) / th)
        if slope_cap is not None:
            c.append(np.array([slope_cap[0] - sr, slope_cap[1] - sl]))
        if outer_cap is not None:
            c.append((outer_cap.w(k_out) - p.w(k_out)) / th)
        return _finite(np.concatenate(c))

    @np.errstate(all="ignore")
    def cons_jac(x, state):
        """Rows of d(cons)/dx, in the same order as cons."""
        kg = state["kg"]
        p = _unpack(x, th)
        S = _slopes_jac(p)
        q = np.sqrt(max(1.0 - p.rho**2, 0.0))
        dmin = np.array([1.0, p.sigma * q, -p.b * p.sigma * p.rho / q if q > 0 else 0.0, 0.0, p.b * q]) / th
        _, Dg = _g_jac(p, kg)
        J = [-S, dmin[None, :], Dg]
        if lo_r is not None or hi_r is not None:
            _, Dw = _w_jac(p, kg)
        if lo_r is not None:
            J += [Dw / th, S]
        if hi_r is not None:
            J += [-Dw / th, -S]
        if len(ask_idx):
            J.append(-_w_jac(p, d.k_ask[ask_idx])[1] / th)
        if slope_cap is not None:
            J.append(-S)
        if outer_cap is not None:
            J.append(-_w_jac(p, k_out)[1] / th)
        return np.nan_to_num(np.vstack(J) * _dp_dx(x, th)[None, :])

    starts = [x_inc] + ([x_anchor] if x_anchor is not None else []) + [_pack(as_raw(e), th) for e in extra_starts]
    best, best_cost = None, obj(x_inc) * (1.0 - MIN_IMPROVEMENT)

    def consider(x) -> bool:
        """Accept x if it beats the best so far and passes every certificate."""
        nonlocal best, best_cost
        p = _order_raw_wings(lo_r, _unpack(x, th))
        c = obj(_pack(p, th))
        if c < best_cost and _violations(p, lo, hi, d, ask_idx) == []:
            best, best_cost = p, c
            return True
        return False

    for x0 in starts:
        if x0 is not x_inc:
            consider(x0)       # a start may itself be a verified improvement
        state = {"kg": kg}
        x = x0
        for _ in range(CUT_ROUNDS):
            # semi-infinite constraints by cutting planes: impose g >= 0 and the calendar
            # inequalities on a grid, certify on every k, add the k where a certificate fails
            r = minimize(obj, x, jac=obj_jac, method="SLSQP",
                         constraints=[{"type": "ineq", "fun": lambda y: cons(y, state),
                                       "jac": lambda y: cons_jac(y, state)}],
                         options={"maxiter": 300, "ftol": 1e-12})
            x = r.x
            if obj(x) >= best_cost or consider(x):
                break
            bad = _violations(_order_raw_wings(lo_r, _unpack(x, th)), lo, hi, d, ask_idx)
            if not bad:   # None: a failure with no location to cut at
                break
            state["kg"] = np.unique(np.concatenate([state["kg"]] + [k + np.linspace(-0.02, 0.02, 9) * max(1.0, abs(k))
                                                                     for k in bad]))
        # last resort: points on the segment back towards the start
        for lam in SHRINK_STEPS:
            y = x0 + lam * (x - x0)
            if obj(y) >= best_cost or consider(y):
                break
    return best


def _order_raw_wings(lo: SVIRaw | None, p: SVIRaw) -> SVIRaw:
    """The optimiser meets ``slope >= slope of lo`` only to its tolerance; a shortfall makes the
    calendar certificate fail far out in a wing. Scale b up (both slopes scale with b) by the
    missing ratio with a 1e-12 slack that dominates rounding, if the shortfall is tiny (<1e-6)
    and Lee's bound still holds. The result is certified like any candidate."""
    if lo is None:
        return p
    (sr, sl), (lr, ll) = _slopes(p), _slopes(lo)
    if sr >= lr and sl >= ll:
        return p
    f = max(lr / sr, ll / sl) * (1.0 + 1e-12)
    if f - 1.0 > 1e-6 or p.b * f * (1 + abs(p.rho)) > 2.0 * (1.0 - LEE_MARGIN):
        return p
    return SVIRaw(p.a, p.b * f, p.rho, p.m, p.sigma)


def make_refiner(eligible: list[bool], backbone: list, loss: str = "soft_l1", previous: list | None = None,
                 stability_weight: float = 0.0):
    """Callback for ``essvi.fit_essvi(refine=...)``: refines expiry i (if eligible and with at
    least MIN_REFINE_QUOTES quotes) above the previous final slice.

    Wings. Beyond its quoted strikes a slice is pure extrapolation, yet every later slice must
    lie above it (calendar), so a greedy maturity-by-maturity fit can let one expiry's wing
    extrapolation lift the term structure after it. Guard (a regulariser, not needed for and not
    part of the certificates): outside its quotes the slice stays below the backbone's *next*
    slice and its wing slopes do not exceed that slice's. Inside its quotes the slice is free
    (bounding it there by the next eSSVI slice pins its shape to the backbone, whose misfit is
    what the refinement is meant to remove). The cost is conservative wings: the eSSVI backbone's
    short-dated wing slopes are held down by psi^2 (1+|rho|) <= 4 theta, so far out-of-the-money
    quotes can sit above the refined smile (see the README, "Wing extrapolation").

    Starts: the incumbent eSSVI slice, the backbone slice and the previous final slice shifted
    to the market's ATM level (its shape is calendar-compatible by construction).

    ``previous`` holds the last published raw SVI slices for the same expiries (or None), used
    as stability anchors."""
    nxt = [backbone[i + 1] if i + 1 < len(backbone) else None for i in range(len(backbone))]

    def refine(i: int, d: SliceData, s, prev):
        if not eligible[i] or len(d.k) < MIN_REFINE_QUOTES:
            return None
        anchor = previous[i] if previous is not None and isinstance(previous[i], SVIRaw) else None
        extra = [backbone[i]]
        if prev is not None:
            p = as_raw(prev)
            th_mkt = float(np.interp(0.0, d.k, d.iv)) ** 2 * d.T
            if th_mkt > p.w(0.0):
                extra.append(SVIRaw(p.a + th_mkt - float(p.w(0.0)), p.b, p.rho, p.m, p.sigma))
        cap = _slopes(as_raw(nxt[i])) if nxt[i] is not None else None
        try:
            return _refine_slice(d, s, prev, None, loss, anchor, stability_weight, cap, extra, nxt[i])
        except (ValueError, ArithmeticError, np.linalg.LinAlgError) as e:
            # contained: this expiry keeps its (certified) eSSVI slice
            log.warning("SVI refinement of expiry %d failed (%s); keeping the eSSVI slice", i, e)
            return None
    return refine


# A refined surface is published only if no expiry fits its quotes worse than the pure eSSVI
# surface does by more than this ratio (plus a small allowance per quote).
HARM_RATIO = 1.25
HARM_ALLOWANCE = 0.05


def _harmless_one(f, b, d: SliceData, loss: str) -> bool:
    return _cost(f.final, d, loss) <= HARM_RATIO * _cost(b.params, d, loss) + HARM_ALLOWANCE * len(d.k)


def _harmless(fits, backbone, data, loss: str) -> bool:
    return all(_harmless_one(f, b, d, loss) for f, b, d in zip(fits, backbone, data))


class _Harmful(Exception):
    """Raised inside a variant's fit at the first expiry it makes worse than pure eSSVI."""


# Variants from tightest to safest (see fit_surface). A looser "svi_lookahead" variant (wings bounded
# only by the asks of later expiries) was removed on 2026-10-23: it failed the do-no-harm test on
# every liquid ticker tested and was never published (README, "Wing extrapolation"). A stored
# previous method that is no longer listed is treated as a first fit.
METHODS = ("svi_capped", "essvi")
# Hysteresis between refreshes: a tighter variant replaces the published one only after it has
# passed the do-no-harm test with a total fit cost at least PROMOTE_MARGIN lower on
# PROMOTE_AFTER consecutive refreshes. A failing variant is replaced at once.
PROMOTE_AFTER = 3
PROMOTE_MARGIN = 0.05


def _total_cost(fits, data, loss: str) -> float:
    return sum(_cost(f.final, d, loss) for f, d in zip(fits, data))


def fit_surface(data: list[SliceData], eligible: list[bool], loss: str = "soft_l1", ask_bounds: bool = True,
                previous: list | None = None, previous_svi: list | None = None,
                stability_weight: float = 0.0, previous_method: str | None = None, streak: int = 0):
    """The published surface: eSSVI with SVI refinement of the eligible expiries.

    Returns (fits, method, streak). ``method`` is one of METHODS, from tightest to safest:
    "svi_capped" (refined, wings capped by the next eSSVI slice) and "essvi" (no refinement). Every variant is arbitrage free by
    construction and certificate; they are never mixed (that could break calendar order). A
    refined variant is admissible only if it does no harm to any expiry relative to pure eSSVI
    (``_harmless``); "essvi" always is.

    Without ``previous_method`` (first fit of a name) the tightest admissible variant is published.
    On a refresh the choice is sticky, because a variant switch moves the wings although the
    market barely moved: the previous variant is kept while admissible (if it is not, the next
    admissible safer one is published at once); the next tighter variant is published only once
    ``streak`` (consecutive refreshes in which it was admissible and PROMOTE_MARGIN cheaper)
    reaches PROMOTE_AFTER. Pass back the returned method and streak on the next refresh."""
    backbone = fit_essvi(data, loss, ask_bounds, previous, stability_weight)
    if not any(eligible):
        return backbone, "essvi", 0
    params = [b.params for b in backbone]
    cache = {"essvi": backbone}

    def guard(i, f):
        if not _harmless_one(f, backbone[i], data[i], loss):
            raise _Harmful

    def surface(method):
        """The variant's surface, or None if it harms an expiry. The fit is sequential and an
        expiry is final once fitted, so the first harmful expiry decides: the rest is not fitted
        (the same decision as _harmless on the full surface, at a fraction of the cost)."""
        if method not in cache:
            refiner = make_refiner(eligible, params, loss, previous_svi, stability_weight)
            try:
                cache[method] = fit_essvi(data, loss, ask_bounds, previous, stability_weight,
                                          refine=refiner, backbone=backbone, on_fit=guard)
            except _Harmful:
                cache[method] = None
        return cache[method]

    def admissible(method):
        return method == "essvi" or surface(method) is not None

    def first_admissible(start: int) -> str:
        return next(m for m in METHODS[start:] if admissible(m))

    if previous_method not in METHODS:
        m = first_admissible(0)
        return surface(m), m, 0
    cur = METHODS.index(previous_method)
    if not admissible(METHODS[cur]):          # step down at once
        m = first_admissible(cur + 1)
        return surface(m), m, 0
    if cur == 0:
        return surface(METHODS[0]), METHODS[0], 0
    tighter = METHODS[cur - 1]
    better = admissible(tighter) and (_total_cost(surface(tighter), data, loss)
                                      <= (1.0 - PROMOTE_MARGIN) * _total_cost(surface(METHODS[cur]), data, loss))
    streak = streak + 1 if better else 0
    if streak >= PROMOTE_AFTER:               # step up after a sustained improvement
        return surface(tighter), tighter, 0
    return surface(METHODS[cur]), METHODS[cur], streak
