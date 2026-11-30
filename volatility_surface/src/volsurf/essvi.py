"""eSSVI volatility surface (Hendriks & Martini 2019), calibrated slice by slice under hard
no-arbitrage constraints (Corbetta, Cohort, Laachir & Martini 2019).

Each expiry is an SSVI slice with its own ATM total variance theta, skew rho and
psi = theta * phi (the ATM slope of the smile):

    w(k) = theta/2 * (1 + rho*(psi/theta)*k + sqrt(((psi/theta)*k + rho)^2 + 1 - rho^2))

Every slice is a raw SVI smile (Gatheral & Jacquier 2014, Lemma 3.3; see ``to_raw``) with 3
parameters instead of 5, so an expiry can be fitted from 3 quotes.

No arbitrage
------------
Butterfly (Gatheral & Jacquier 2014, Thm 4.2 written in psi):
    psi * (1 + |rho|) < 4        and        psi^2 * (1 + |rho|) <= 4 * theta.
These are sufficient for g(k) >= 0 at every k. The first is strict: the wing slopes of w are
psi * (1 +- rho) / 2, and Lee's moment formula needs them below 2 for call prices to vanish as
k -> +infinity; it is imposed with the relative margin ``LEE_MARGIN``.

Calendar (total variance non-decreasing in maturity at every k), slice i against slice i-1:

* Asymptotes. As k -> +inf, w(k) - (1 + rho)/2 * (psi k + theta) -> 0 from above, and as
  k -> -inf, w(k) - (1 - rho)/2 * (theta - psi k) -> 0 from above. The excess over the
  asymptote is at most theta^2 (1 - rho^2) / (4 |psi k + rho theta|). Both wing slopes
  psi * (1 +- rho) are made non-decreasing (``_order_wings``, exact in floating point). Where a
  slope strictly increases the difference of the two smiles grows linearly in that wing; where
  it is equal (e.g. both slices at Lee's bound) the asymptote intercept must be strictly higher,
  so the difference tends to a positive constant. Strict increase is not required: Lee's bound
  caps the slopes, and a slice fitted at the cap would otherwise leave no feasible later slice.
* Finite part. ``calendar_gap`` computes min_k (w_i - w_{i-1}) / theta_{i-1}: it finds,
  from the bounds above, a range [-K_l, K_r] outside which the difference is provably
  positive, samples it densely and refines every sampled local minimum with a bounded scalar
  minimiser. The fit imposes the difference on a grid (SLSQP constraint); if the exact gap is
  still negative between grid points, theta_i is raised until it is not. Raising theta with
  psi and rho fixed raises w at every k (dw/dtheta = (1 + (rho psi k + theta)/S)/2 >= 0, with
  S^2 = (psi k + rho theta)^2 + theta^2 (1 - rho^2) >= (rho psi k + theta)^2), keeps the wing
  slopes and keeps both butterfly conditions.

The fit runs slice by slice in increasing maturity. The previous slice with theta nudged up is
always feasible, so every expiry gets a fit. Conditions on (theta, psi, rho) alone (theta and
psi increasing, |delta(rho psi)| <= delta psi) are *not* sufficient for calendar freedom: a
Monte Carlo check found crossings in about 16% of random parameter pairs that satisfy them.
``check_surface`` re-verifies every condition after the fit.

Ask-only bounds
---------------
On illiquid names many contracts have an ask but no bid. A fair value above the price at which
the option can be bought misleads a buyer. With ``ask_bounds``, a slice whose free fit prices
an ask-only quote above its ask is refitted with sigma_model(k) <= sigma_ask(k) as constraints.
The constrained fit is kept only if it still fits the two-sided quotes (see
``ASK_BOUND_MAX_COST_RATIO`` / ``ASK_BOUND_MAX_INSIDE_LOSS``): one stale or tick-rounded ask in
a far wing must not drag the whole smile away from the market. The pipeline flags slices where an ask
is still exceeded.

Stability between refreshes
---------------------------
A sequential fit propagates a change at the short end into later expiries. Passing the previous
surface as ``previous`` with ``stability_weight > 0`` adds a penalty on the distance (in the
fitted log-parameters) to the previous parameters of the same expiry, so a refresh that brings
no new information leaves the surface where it was.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from scipy.optimize import minimize, minimize_scalar

from . import arbitrage
from .svi import SVIRaw

FEAS_TOL = 1e-9
RHO_MAX = 0.999      # |rho| = 1 is a degenerate smile (one flat wing)
LEE_MARGIN = 1e-6    # psi (1 + |rho|) <= 4 (1 - LEE_MARGIN): wing slope strictly below 2
# Relative margin on the grid no-crossing constraint (far below any quoted precision). The
# exact gap between grid points is then checked by calendar_gap and repaired if needed.
CALENDAR_MARGIN = 1e-6
# The ask-constrained fit is kept if either its fit cost on the two-sided quotes is at most
# ASK_BOUND_MAX_COST_RATIO times the unconstrained cost (plus a small allowance), or it loses
# at most ASK_BOUND_MAX_INSIDE_LOSS of the share of two-sided quotes it prices inside bid-ask.
ASK_BOUND_MAX_COST_RATIO = 2.0
ASK_BOUND_MAX_INSIDE_LOSS = 0.2


def _share_inside(s: "SSVISlice", d: "SliceData") -> float:
    """Share of two-sided quotes priced inside bid-ask (|weight * error| <= 1/2 when the mid is central)."""
    return float(np.mean(np.abs(d.weight * (s.implied_vol(d.k, d.T) - d.iv)) <= 0.5 + 1e-12))


def _fit_cost(s: "SSVISlice", d: "SliceData") -> float:
    r = d.weight * (s.implied_vol(d.k, d.T) - d.iv)
    return float(np.sum(2.0 * (np.sqrt(1.0 + r * r) - 1.0)))


@dataclass(frozen=True)
class SSVISlice:
    theta: float  # ATM total implied variance
    psi: float    # theta * phi: ATM slope scale of the smile
    rho: float    # skew

    @np.errstate(all="ignore")
    def w(self, k):
        k = np.asarray(k, dtype=float)
        pk = self.psi * k / self.theta
        return 0.5 * self.theta * (1.0 + self.rho * pk + np.sqrt((pk + self.rho) ** 2 + 1.0 - self.rho**2))

    def derivatives(self, k):
        k = np.asarray(k, dtype=float)
        t, p, r = self.theta, self.psi, self.rho
        a = p / t
        z = a * k + r
        s = np.sqrt(z * z + 1.0 - r * r)
        w = 0.5 * t * (1.0 + r * a * k + s)
        dw = 0.5 * t * (r * a + a * z / s)
        d2w = 0.5 * t * a * a * (1.0 - r * r) / s**3
        return w, dw, d2w

    def implied_vol(self, k, T: float):
        return np.sqrt(np.maximum(self.w(k), 0.0) / T)

    def g(self, k):
        """Gatheral-Jacquier density factor; g >= 0 everywhere means no butterfly arbitrage."""
        k = np.asarray(k, dtype=float)
        w, dw, d2w = self.derivatives(k)
        with np.errstate(divide="ignore", invalid="ignore"):
            return (1.0 - k * dw / (2.0 * w)) ** 2 - 0.25 * dw**2 * (1.0 / w + 0.25) + 0.5 * d2w

    def min_g(self, k_grid) -> float:
        return float(np.min(np.where(self.w(k_grid) > 0, self.g(k_grid), -1.0)))

    def satisfies_butterfly_conditions(self, tol: float = 1e-9) -> bool:
        m = 1.0 + abs(self.rho)
        return self.psi * m < 4.0 and self.psi**2 * m <= 4.0 * self.theta + tol

    def to_raw(self) -> SVIRaw:
        """The same smile as raw SVI (Gatheral & Jacquier 2014, Lemma 3.3)."""
        phi = self.psi / self.theta
        return SVIRaw(a=0.5 * self.theta * (1.0 - self.rho**2), b=0.5 * self.psi, rho=self.rho,
                      m=-self.rho / phi, sigma=np.sqrt(1.0 - self.rho**2) / phi)

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class SliceData:
    """What the fitter needs for one expiry."""

    T: float
    k: np.ndarray
    iv: np.ndarray          # mid implied vol
    weight: np.ndarray      # 1 / (ask IV - bid IV)
    k_ask: np.ndarray       # ask-only quotes: model IV must stay <= iv_ask
    iv_ask: np.ndarray
    iv_hi: np.ndarray | None = None  # ask IV of the two-sided quotes (used by the SVI refinement)


@dataclass
class SliceFit:
    params: SSVISlice       # the eSSVI slice
    ask_bounds_used: bool   # True if the ask-only constraints were applied to this slice
    fallback: bool          # True if no optimiser run was feasible (previous slice nudged up)
    refined: SVIRaw | None = None  # raw SVI refinement of params, when one was accepted

    @property
    def final(self):
        """The published slice: the refinement when there is one, else the eSSVI slice."""
        return self.refined if self.refined is not None else self.params


def _view(p) -> SSVISlice:
    """(theta, psi, rho) of any slice for the slope and scale logic of the fit: an SSVI slice
    itself; for raw SVI, theta = w(0) and (psi, rho) = (2b, rho), which gives the same wing
    slopes psi (1 +- rho) / 2 = b (1 +- rho). Its ``w`` is only the real one for SSVI."""
    return p if isinstance(p, SSVISlice) else SSVISlice(float(p.w(0.0)), 2.0 * p.b, p.rho)


def _gap(prev, s: SSVISlice) -> float:
    """Exact calendar gap of s over prev, relative to prev's ATM total variance."""
    if isinstance(prev, SSVISlice):
        return calendar_gap(prev, s)[0]
    return arbitrage.calendar_gap(prev, s)[0]


def _finite(c):
    """Constraint values with NaN/inf read as infeasible, so the optimiser never sees a NaN."""
    return np.nan_to_num(np.asarray(c, dtype=float), nan=-1.0, posinf=1e6, neginf=-1e6)


def _unpack(x):
    x0, x1 = np.clip(x[:2], -50.0, 50.0)  # SLSQP can probe far outside; keep exp() finite
    return float(np.exp(x0)), float(np.exp(x1)), float(RHO_MAX * np.tanh(x[2]))


def _pack(theta, psi, rho):
    return np.array([np.log(theta), np.log(max(psi, 1e-8)), np.arctanh(np.clip(rho / RHO_MAX, -0.99, 0.99))])


def crossing_grid(a: SSVISlice, b: SSVISlice) -> np.ndarray:
    """k grid wide enough to cover the bend of both slices (scale theta/psi), and fine around
    the money, where two short expiries can be very close; beyond it the difference is set by
    the wing slopes, which are constrained separately."""
    scale = min(max(a.theta / a.psi, b.theta / b.psi), 1e3)
    fine = min(a.theta / a.psi, b.theta / b.psi)
    return np.concatenate([np.linspace(-2.0 - 12.0 * scale, 2.0 + 12.0 * scale, 801),
                           np.linspace(-0.5, 0.5, 201), np.linspace(-10.0 * fine, 10.0 * fine, 801)])


def _wing_ok(a: SSVISlice, b: SSVISlice) -> bool:
    """Both wing slopes of b at least those of a."""
    return b.psi * (1 + b.rho) >= a.psi * (1 + a.rho) and b.psi * (1 - b.rho) >= a.psi * (1 - a.rho)


def _tail_start(a: SSVISlice, b: SSVISlice, side: int) -> float:
    """|k| beyond which w_b - w_a > 0 is guaranteed on one wing (side = +1 right, -1 left).

    On that wing w_b - w_a >= A_b - A_a - E_a, with asymptotes A = (1 +- rho)/2 (theta +- psi k)
    and excess E_a <= theta_a^2 (1 - rho_a^2) / (4 |psi_a k + rho_a theta_a|). The lower bound
    increases with |k| once |k| is past the vertex of a, so the first |k| where it is positive
    works for every larger |k|. Requires ordered slopes (_wing_ok); with equal slopes the
    intercept of b must be strictly above that of a (otherwise inf: no certificate)."""
    sa, sb = a.psi * (1 + side * a.rho), b.psi * (1 + side * b.rho)
    ds, dc = 0.5 * (sb - sa), 0.5 * (b.theta * (1 + side * b.rho) - a.theta * (1 + side * a.rho))
    if ds <= 0.0 and dc <= 0.0:
        return np.inf
    K = 2.0 + abs(a.rho) * a.theta / a.psi
    for _ in range(200):
        x = side * K
        if ds * K + dc > a.theta**2 * (1 - a.rho**2) / (4.0 * abs(a.psi * x + a.rho * a.theta)):
            return K
        K *= 1.5
    return np.inf


def calendar_gap(a: SSVISlice, b: SSVISlice) -> tuple[float, float]:
    """min over all real k of (w_b(k) - w_a(k)) / theta_a, and where it is reached.

    -inf if a wing slope of b is below that of a, or equal with an intercept not strictly above
    (no certificate that the smiles do not cross far out)."""
    if not _wing_ok(a, b):
        return -np.inf, np.nan
    K_r, K_l = _tail_start(a, b, +1), _tail_start(a, b, -1)
    if not (np.isfinite(K_r) and np.isfinite(K_l)):
        return -np.inf, np.nan
    fine = min(a.theta / a.psi, b.theta / b.psi)
    grid = np.unique(np.concatenate([
        crossing_grid(a, b), np.linspace(-K_l, K_r, 4001), np.linspace(-10 * fine, 10 * fine, 2001),
        -np.geomspace(1e-3, K_l, 400), np.geomspace(1e-3, K_r, 400), [0.0]]))
    grid = grid[(grid >= -K_l) & (grid <= K_r)]

    def f(k):
        return (b.w(k) - a.w(k)) / a.theta

    v = f(grid)
    best_v, best_k = float(v.min()), float(grid[v.argmin()])
    # refine every sampled local minimum between its neighbours
    idx = np.where((v[1:-1] <= v[:-2]) & (v[1:-1] <= v[2:]))[0] + 1
    for i in idx[np.argsort(v[idx])][:50]:
        r = minimize_scalar(f, bounds=(grid[i - 1], grid[i + 1]), method="bounded", options={"xatol": 1e-12})
        if r.fun < best_v:
            best_v, best_k = float(r.fun), float(r.x)
    return best_v, best_k


def _order_wings(prev, s: SSVISlice) -> SSVISlice:
    """Make both wing slopes of s at least those of prev, exactly in floating point.

    The optimiser meets the slope constraint only to its tolerance. If it is short on a wing,
    psi is scaled up (both slopes scale with psi, rho fixed) with a 1e-12 relative slack that
    dominates rounding; if that would break Lee's bound, prev's (psi, rho) are reused, which
    gives identical slopes. theta is then raised, if needed, to keep psi^2 (1+|rho|) <= 4 theta.
    ``prev`` may be raw SVI (compared through its wing slopes, see _view)."""
    prev = _view(prev)
    if _wing_ok(prev, s):
        return s
    f = max(prev.psi * (1 + prev.rho) / (s.psi * (1 + s.rho)),
            prev.psi * (1 - prev.rho) / (s.psi * (1 - s.rho))) * (1.0 + 1e-12)
    cand = SSVISlice(s.theta, s.psi * f, s.rho)
    if not (_wing_ok(prev, cand) and cand.psi * (1 + abs(cand.rho)) <= 4.0 * (1.0 - LEE_MARGIN)):
        cand = SSVISlice(s.theta, prev.psi, prev.rho)
    theta_min = cand.psi**2 * (1 + abs(cand.rho)) / 4.0 * (1.0 + 1e-12)
    return SSVISlice(max(cand.theta, theta_min, prev.theta), cand.psi, cand.rho)


def _repair_calendar(prev, s: SSVISlice) -> SSVISlice:
    """Raise theta of s (psi, rho fixed) until it is nowhere below prev (SSVI or raw SVI).
    Raising theta raises w everywhere and keeps the wing slopes and both butterfly conditions;
    it also raises both asymptote intercepts without bound, so with ordered slopes
    (_order_wings) it terminates."""
    s = _order_wings(prev, s)
    th_prev = _view(prev).theta
    gap = _gap(prev, s)
    step = max(-gap, 0.0) * th_prev / s.theta + 1e-9 if np.isfinite(gap) else 1e-3
    for _ in range(80):
        if gap >= 0.0:
            return s
        s = SSVISlice(s.theta * (1.0 + step), s.psi, s.rho)
        gap = _gap(prev, s)
        step *= 2.0
    raise RuntimeError("calendar repair did not converge")


def _fit_slice(d: SliceData, prev, loss: str, use_bounds: bool,
               anchor: SSVISlice | None, stability_weight: float) -> tuple[SSVISlice, bool]:
    """Best feasible SSVI slice for d above ``prev`` (SSVI or raw SVI), or (None, False)."""
    k, iv, wt, T = d.k, d.iv, d.weight, d.T
    pw = prev                                  # the real previous smile (its w)
    prev = _view(prev) if prev is not None else None
    th_mkt = max(float(np.interp(0.0, k, iv)) ** 2 * T, 1e-12)  # 0DTE: theta can be ~1e-7
    x_anchor = _pack(anchor.theta, anchor.psi, anchor.rho) if anchor is not None else None

    @np.errstate(all="ignore")  # the optimiser may probe theta -> 0; such points come out infeasible
    def obj(x):
        th, ps, rh = _unpack(x)
        pk = ps * k / th
        w = 0.5 * th * (1.0 + rh * pk + np.sqrt((pk + rh) ** 2 + 1.0 - rh * rh))
        r = wt * (np.sqrt(np.maximum(w, 0.0) / T) - iv)
        f = np.sum(2.0 * (np.sqrt(1.0 + r * r) - 1.0)) if loss == "soft_l1" else np.sum(r * r)
        if x_anchor is not None and stability_weight > 0:
            f += stability_weight * len(k) * float(np.sum((x - x_anchor) ** 2))
        return float(f) if np.isfinite(f) else 1e12

    def butterfly(x):
        th, ps, rh = _unpack(x)
        m = 1.0 + abs(rh)
        return _finite(np.array([4.0 * (1.0 - LEE_MARGIN) - ps * m, 4.0 * th - ps * ps * m]))

    cons = [{"type": "ineq", "fun": butterfly}]
    if prev is not None:
        def calendar(x, p=prev):
            s = SSVISlice(*_unpack(x))
            kg = crossing_grid(s, p)
            d_ = (s.w(kg) - pw.w(kg)) / p.theta - CALENDAR_MARGIN
            return _finite(np.concatenate([d_, [
                s.psi * (1 + s.rho) - p.psi * (1 + p.rho),
                s.psi * (1 - s.rho) - p.psi * (1 - p.rho), s.theta - p.theta]]))
        cons.append({"type": "ineq", "fun": calendar})
    if use_bounds and len(d.k_ask):
        w_ask = d.iv_ask**2 * T

        def ask(x):
            s = SSVISlice(*_unpack(x))
            return _finite((w_ask - s.w(d.k_ask)) / th_mkt)
        cons.append({"type": "ineq", "fun": ask})

    if prev is not None:
        th0 = max(th_mkt, prev.theta * 1.0001)
        starts = [(th0, prev.psi * 1.0001, prev.rho), (th0, prev.psi * 1.05, prev.rho),
                  (th0, prev.psi * 1.2, prev.rho), (th0, prev.psi * 1.5, 0.5 * prev.rho),
                  (prev.theta * 1.0001, prev.psi * 1.0001, prev.rho)]
    else:
        starts = [(th_mkt, ps, rh) for ps in (0.3 * np.sqrt(th_mkt), np.sqrt(th_mkt)) for rh in (-0.6, -0.2, 0.2)]
    if anchor is not None:
        starts.insert(0, (anchor.theta, anchor.psi, anchor.rho))

    best = None
    for th0, ps0, rh0 in starts:
        r = minimize(obj, _pack(th0, ps0, rh0), method="SLSQP", constraints=cons,
                     options={"maxiter": 500, "ftol": 1e-12})
        feasible = all(np.min(c["fun"](r.x)) >= -FEAS_TOL for c in cons)
        if feasible and (best is None or r.fun < best.fun):
            best = r
    if best is None:
        return None, False
    return SSVISlice(*_unpack(best.x)), True


def fit_essvi(data: list[SliceData], loss: str = "soft_l1", ask_bounds: bool = True,
              previous: list[SSVISlice | None] | None = None, stability_weight: float = 0.0,
              refine=None, backbone: list[SliceFit] | None = None, on_fit=None) -> list[SliceFit]:
    """Fit an arbitrage-free eSSVI surface to slices sorted by increasing maturity.

    ``previous`` (optional) holds the last published parameters for the same expiries, used
    as anchors when ``stability_weight > 0``.

    ``refine`` (optional) is called as ``refine(i, d, s, prev)`` after the eSSVI slice s of
    expiry i is fitted above the previous *final* slice ``prev``; it returns a raw SVI slice
    certified arbitrage free above ``prev`` (or None). The next expiry is then fitted above that
    slice. This keeps every step feasible: an SSVI slice with wing slopes at least those of any
    Lee-compliant raw SVI slice and a large enough theta lies above it (see _repair_calendar).

    ``backbone`` (optional, with ``refine``) is a fitted pure eSSVI surface for the same data: its
    slice i is reused as is whenever it is still above the final slice i-1.

    ``on_fit`` (optional) is called as ``on_fit(i, fit)`` once expiry i is final; an exception it
    raises stops the fit (used to abandon a variant as soon as it cannot be published)."""
    out, prev = [], None
    for i, d in enumerate(data):
        anchor = previous[i] if previous is not None else None
        if backbone is not None:
            b = backbone[i]
            if prev is None or (_wing_ok(_view(prev), b.params) and _gap(prev, b.params) >= 0.0):
                r = refine(i, d, b.params, prev) if refine is not None else None
                out.append(SliceFit(b.params, b.ask_bounds_used, b.fallback, r))
                prev = r if r is not None else b.params
                if on_fit is not None:
                    on_fit(i, out[-1])
                continue
        s, ok = _fit_slice(d, prev, loss, False, anchor, stability_weight)
        used_bounds = False
        if ask_bounds and len(d.k_ask) and ok and np.any(s.implied_vol(d.k_ask, d.T) > d.iv_ask + 1e-9):
            # The free fit prices some ask-only quote above its ask: refit with the asks as
            # constraints, but keep the result only if it still fits the two-sided quotes
            # (a single stale or tick-rounded ask must not drag the whole smile off the market).
            sb, okb = _fit_slice(d, prev, loss, True, anchor, stability_weight)
            if okb and (_fit_cost(sb, d) <= ASK_BOUND_MAX_COST_RATIO * _fit_cost(s, d) + 0.01 * len(d.k)
                        or _share_inside(sb, d) >= _share_inside(s, d) - ASK_BOUND_MAX_INSIDE_LOSS):
                s, used_bounds = sb, True
        fallback = not ok
        if fallback:  # previous slice, scaled up, is always arbitrage-free against it
            th_mkt = max(float(np.interp(0.0, d.k, d.iv)) ** 2 * d.T, 1e-12)
            pv = _view(prev) if prev is not None else None
            if pv is not None:
                # psi scaled by 1.0001 (wing slopes up); theta scaled at least as much keeps
                # psi^2 (1+|rho|) <= 4 theta; psi (1+|rho|) < 4 is kept unless prev was within
                # 1e-4 of the bound, in which case psi stays (equal slopes) and only theta rises,
                # which puts both asymptote intercepts strictly above prev's.
                # (a raw SVI prev is only matched in its slopes: the repair below lifts theta.)
                ps = pv.psi * 1.0001 if pv.psi * 1.0001 * (1 + abs(pv.rho)) <= 4 * (1 - LEE_MARGIN) else pv.psi
                th_bf = ps**2 * (1 + abs(pv.rho)) / 4.0 * (1.0 + 1e-12)
                s = SSVISlice(max(th_mkt, pv.theta * 1.0002, th_bf), ps, pv.rho)
            else:
                s = SSVISlice(th_mkt, min(np.sqrt(th_mkt), 1.0) * 0.5, 0.0)
        if prev is not None:
            s = _repair_calendar(prev, s)
        r = refine(i, d, s, prev) if refine is not None else None
        out.append(SliceFit(s, used_bounds, fallback, r))
        prev = r if r is not None else s
        if on_fit is not None:
            on_fit(i, out[-1])
    return out


def check_surface(slices: list[SSVISlice], k_grid=None) -> dict:
    """Arbitrage check of a fitted surface (slices sorted by maturity).

    Butterfly: the Gatheral-Jacquier conditions (sufficient for g >= 0 at every k, with the
    wing slope strictly below 2), plus the smallest g on a grid as a numerical cross-check.
    Calendar: ``calendar_gap`` for every consecutive pair (all k, wings included).
    Used after every fit: nothing is taken on faith."""
    kg = np.linspace(-1.5, 1.5, 1201) if k_grid is None else np.asarray(k_grid, dtype=float)
    min_g = [s.min_g(kg) for s in slices]
    conditions = [s.satisfies_butterfly_conditions() for s in slices]
    crossings, gaps = [], []
    for i, (a, b) in enumerate(zip(slices[:-1], slices[1:])):
        gap, _ = calendar_gap(a, b)
        gaps.append(gap)
        if gap < 0.0:
            crossings.append((i, i + 1))
    return {"min_g": min_g, "butterfly_free": all(conditions) and all(m >= -1e-10 for m in min_g),
            "calendar_gaps": gaps, "calendar_crossings": crossings, "calendar_free": not crossings}
