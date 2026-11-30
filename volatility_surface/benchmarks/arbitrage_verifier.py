"""Independent static-arbitrage verifier for implied total-variance smiles.

Deliberately shares no code with the fitters in ``volsurf``: parameters are read from the slice
objects and every formula is re-derived here, so a bug in a fitter's own checks cannot hide.
Used by ``tests/test_arbitrage_verifier.py`` and ``run_benchmark.py``.

Slices
------
Any object with ``a, b, rho, m, sigma`` is raw SVI:
    w(k) = a + b (rho x + sqrt(x^2 + sigma^2)),   x = k - m
    w'   = b (rho + x / sqrt(x^2 + sigma^2))
    w''  = b sigma^2 / (x^2 + sigma^2)^(3/2)
Any object with ``theta, psi, rho`` is (e)SSVI, phi = psi / theta:
    w(k) = theta/2 (1 + rho phi k + sqrt((phi k + rho)^2 + 1 - rho^2))
which is raw SVI with (Gatheral & Jacquier 2014, Lemma 3.3, re-derived by completing the square)
    a = theta (1 - rho^2) / 2,  b = theta phi / 2 = psi / 2,  m = -rho / phi,  sigma = sqrt(1 - rho^2) / phi.
Anything else with only ``w(k)`` is checked numerically (finite differences), without the
asymptotic certificates.

Butterfly (Gatheral & Jacquier 2014, Lemma 2.2): the density is non-negative iff
    g(k) = (1 - k w'/(2w))^2 - (w'^2 / 4) (1/w + 1/4) + w''/2 >= 0   for all k,
together with d_+(k) = -k/sqrt(w) + sqrt(w)/2 -> -inf as k -> +inf (call price -> 0).

Wing limits of g for raw SVI. Right wing slope s+ = b (1 + rho), left s- = b (1 - rho).
If s > 0: w = s|k| + c + O(1/|k|), w' -> +-s, w'' -> 0, and k w' / (2w) -> 1/2, so
    lim g = (1 - 1/2)^2 - s^2/16 = (4 - s^2) / 16.
If s = 0 (rho = -1 on the right, +1 on the left): w -> a (+ b sigma^2 / (2|x|)), k w' -> 0, so lim g = 1
(provided a > 0). Hence a slope s > 2 gives g < 0 far in that wing.

Lee (2004) moment formula: wing slopes of w are at most 2. With s+ = 2 exactly, d_+ =
-k/sqrt(w) + sqrt(w)/2 -> -sqrt(k/2) + sqrt(2k)/2 + O(1/sqrt k) -> finite/0, so the call price does not
go to 0 as K -> inf: equality on the right is treated as a failure. (On the left the analogous
condition is put prices -> 0 as K -> 0; s- = 2 is also treated as a failure.)

Positivity: min_k w = a + b sigma sqrt(1 - rho^2) for |rho| < 1 (a + 0 if |rho| = 1, approached
asymptotically); required > 0.

Calendar (no static arbitrage across maturities at fixed k = ln(K/F_T)): w_{j}(k) >= w_{i}(k) for T_j > T_i
and all k. Asymptotes of raw SVI:
    right: w ~ a + b (1 + rho)(k - m)  -> slope b(1+rho), intercept a - b(1+rho) m
    left : w ~ a - b (1 - rho)(k - m)  -> slope b(1-rho) in |k|, intercept a + b(1-rho) m
and both approach from above as + b sigma^2 / (2|k - m|). As k -> +-inf the difference is
(slope_j - slope_i)|k| + (intercept_j - intercept_i) + (b_j sigma_j^2 - b_i sigma_i^2) / (2|k|) + ...,
so we require, per wing, slope_j > slope_i, or equal slopes and intercept_j > intercept_i, or both
equal and b_j sigma_j^2 >= b_i sigma_i^2.

Finite region: dense grids (uniform over the bends, log-spaced out to |k| = 1e4) followed by a
bounded scalar minimisation around every local minimum of the sampled function.

Price space cross-check: normalised Black call c(k) = N(d1) - e^k N(d2), d1,2 = -k/sqrt(w) +- sqrt(w)/2,
as a function of K = e^k (forward 1): non-increasing, convex (second divided differences >= -tol),
max(1 - K, 0) <= c <= 1; and across maturities c_j(k) >= c_i(k).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.stats import norm

G_TOL = 1e-10       # g >= -G_TOL
CAL_TOL = 1e-10     # relative to theta_i
PRICE_TOL = 1e-10
SLOPE_TOL = 1e-12


@dataclass
class Raw:
    a: float
    b: float
    rho: float
    m: float
    sigma: float

    def w(self, k):
        x = np.asarray(k, dtype=float) - self.m
        return self.a + self.b * (self.rho * x + np.sqrt(x * x + self.sigma**2))

    def d1(self, k):
        x = np.asarray(k, dtype=float) - self.m
        return self.b * (self.rho + x / np.sqrt(x * x + self.sigma**2))

    def d2(self, k):
        x = np.asarray(k, dtype=float) - self.m
        return self.b * self.sigma**2 / (x * x + self.sigma**2) ** 1.5

    def slopes(self):
        return self.b * (1 + self.rho), self.b * (1 - self.rho)          # right, left (in |k|)

    def intercepts(self):
        return self.a - self.b * (1 + self.rho) * self.m, self.a + self.b * (1 - self.rho) * self.m

    def min_w(self):
        return self.a + self.b * self.sigma * np.sqrt(max(1 - self.rho**2, 0.0))

    def scale(self):
        return max(self.sigma, 1e-8)


def to_raw(s) -> Raw | None:
    if all(hasattr(s, n) for n in ("a", "b", "rho", "m", "sigma")):
        return Raw(float(s.a), float(s.b), float(s.rho), float(s.m), float(s.sigma))
    if all(hasattr(s, n) for n in ("theta", "psi", "rho")):
        th, ps, r = float(s.theta), float(s.psi), float(s.rho)
        phi = ps / th
        return Raw(th * (1 - r * r) / 2, ps / 2, r, -r / phi, np.sqrt(max(1 - r * r, 0.0)) / phi)
    return None


def _g(w, w1, w2, k):
    with np.errstate(divide="ignore", invalid="ignore"):
        return (1 - k * w1 / (2 * w)) ** 2 - w1 * w1 / 4 * (1 / w + 0.25) + w2 / 2


def _grid(center: float, scale: float, extra=()) -> np.ndarray:
    L = max(3.0, abs(center) + 30 * scale)
    parts = [np.linspace(-L, L, 6001), np.linspace(center - 10 * scale, center + 10 * scale, 2001),
             np.geomspace(L, 1e4, 400), -np.geomspace(L, 1e4, 400)]
    parts += [np.linspace(c - 10 * s, c + 10 * s, 2001) for c, s in extra]
    return np.unique(np.concatenate(parts))


def _refine_min(f, grid):
    """Global min of f: sample on grid, then bounded minimisation around each local minimum."""
    v = f(grid)
    v = np.where(np.isfinite(v), v, -np.inf)
    best_k, best_v = grid[int(np.argmin(v))], float(np.min(v))
    idx = np.where((v[1:-1] <= v[:-2]) & (v[1:-1] <= v[2:]))[0] + 1
    if len(idx) > 50:
        idx = idx[np.argsort(v[idx])[:50]]
    for i in idx:
        r = minimize_scalar(lambda x: float(f(np.array([x]))[0]), bounds=(grid[i - 1], grid[i + 1]),
                            method="bounded", options={"xatol": 1e-12})
        if r.fun < best_v:
            best_k, best_v = float(r.x), float(r.fun)
    return best_k, best_v


@dataclass
class SliceReport:
    min_g: float
    k_min_g: float
    min_w: float
    lee_ok: bool
    wing_g_limits: tuple
    price_ok: bool
    price_worst: dict
    issues: list = field(default_factory=list)

    @property
    def ok(self):
        return not self.issues


def check_slice(s, T: float) -> SliceReport:
    raw = to_raw(s)
    issues = []
    if raw is not None:
        f_g = lambda k: _g(raw.w(k), raw.d1(k), raw.d2(k), k)
        grid = _grid(raw.m, raw.scale())
        minw = raw.min_w()
        sp, sm = raw.slopes()
        lims = tuple((4 - x * x) / 16 if x > SLOPE_TOL else 1.0 for x in (sp, sm))
        lee_ok = sp < 2 - 1e-12 and sm < 2 - 1e-12
        if not lee_ok:
            issues.append(f"Lee bound: slopes right {sp:.6g}, left {sm:.6g} (must be < 2)")
        if min(lims) < -G_TOL:
            issues.append(f"g < 0 in a wing: limits {lims}")
        if minw <= 0:
            issues.append(f"w not positive: min w = {minw:.3g}")
        wfun = raw.w
    else:  # numerical fallback
        h = 1e-4
        wfun = s.w
        f_g = lambda k: _g(s.w(k), (s.w(k + h) - s.w(k - h)) / (2 * h), (s.w(k + h) - 2 * s.w(k) + s.w(k - h)) / h**2, k)
        grid = _grid(0.0, 0.1)
        minw = float(np.min(s.w(grid)))
        lims, lee_ok = (np.nan, np.nan), True
        if minw <= 0:
            issues.append(f"w not positive on grid: {minw:.3g}")
    kg, mg = _refine_min(f_g, grid)
    if mg < -G_TOL:
        issues.append(f"butterfly: min g = {mg:.3g} at k = {kg:.4g}")
    pok, pw = _price_checks(wfun)
    if not pok:
        issues.append(f"price space: {pw}")
    return SliceReport(mg, kg, minw, lee_ok, lims, pok, pw, issues)


def _calls(wfun, k):
    w = np.maximum(wfun(k), 1e-300)
    sw = np.sqrt(w)
    d1 = -k / sw + sw / 2
    return norm.cdf(d1) - np.exp(k) * norm.cdf(d1 - sw)


def _price_checks(wfun):
    k = np.linspace(-3, 3, 12001)
    K = np.exp(k)
    c = _calls(wfun, k)
    h = np.diff(K)
    dc = np.diff(c) / h
    mono = float(np.max(dc))                         # must be <= 0 (up to rounding)
    d2 = np.diff(dc) / (0.5 * (h[1:] + h[:-1]))
    # rounding bound of a second divided difference: each price carries an absolute error of
    # about eps * max(1, K) (difference of two terms of that size)
    eps = np.finfo(float).eps
    err = 16 * eps * np.maximum(1.0, K[1:-1]) * (1 / h[1:] + 1 / h[:-1]) / (0.5 * (h[1:] + h[:-1]))
    conv = float(np.min(d2 + err))                   # must be >= 0
    lower = float(np.min(c - np.maximum(1 - K, 0)))
    upper = float(np.max(c - 1))
    mono_err = float(np.max(dc - 4 * eps * np.maximum(1.0, K[1:]) / h))
    worst = {"max_dC/dK": mono, "min_d2C/dK2 (rounding-adjusted)": conv, "min_c-intrinsic": lower, "max_c-1": upper}
    ok = mono_err <= 0 and conv >= 0 and lower >= -PRICE_TOL and upper <= PRICE_TOL
    return ok, worst


@dataclass
class PairReport:
    i: int
    j: int
    worst_rel: float
    k_worst: float
    asym_ok: bool
    price_ok: bool
    issues: list = field(default_factory=list)


def _wing_order(ri: Raw, rj: Raw, side: int) -> tuple[bool, str]:
    si, sj = ri.slopes()[side], rj.slopes()[side]
    ci, cj = ri.intercepts()[side], rj.intercepts()[side]
    if sj > si + SLOPE_TOL:
        return True, ""
    if sj < si - SLOPE_TOL:
        # the asymptotes cross at |k| ~ (intercept_j - intercept_i) / (slope_i - slope_j) (+ m-shift):
        # reported so a crossing at an astronomically far strike can be told from a material one
        kx = (cj - ci) / (si - sj)
        return False, (f"{'right' if side == 0 else 'left'} wing slope {sj:.10g} < {si:.10g} "
                       f"(diff {sj - si:.2e}; asymptotes cross near |k| = {kx:.3g})")
    if cj > ci + 1e-14:
        return True, ""
    if cj < ci - 1e-14:
        return False, f"{'right' if side == 0 else 'left'} wing: equal slopes, intercept {cj:.6g} < {ci:.6g}"
    if rj.b * rj.sigma**2 >= ri.b * ri.sigma**2:
        return True, ""
    return False, "equal asymptotes, later slice approaches from below"


def check_pair(si, sj, i=0, j=1) -> PairReport:
    ri, rj = to_raw(si), to_raw(sj)
    issues, asym_ok = [], True
    theta_i = float(si.w(np.array([0.0]))[0])
    if ri is not None and rj is not None:
        grid = _grid(ri.m, ri.scale(), extra=[(rj.m, rj.scale())])
        for side in (0, 1):
            ok, msg = _wing_order(ri, rj, side)
            if not ok:
                asym_ok = False
                issues.append("calendar asymptote: " + msg)
    else:
        grid = _grid(0.0, 0.1)
    f = lambda k: (sj.w(k) - si.w(k)) / theta_i
    kw, vw = _refine_min(f, grid)
    if vw < -CAL_TOL:
        issues.append(f"calendar: w_j - w_i = {vw:.3g} * theta_i at k = {kw:.4g}")
    k = np.linspace(-3, 3, 6001)
    dc = float(np.min(_calls(sj.w, k) - _calls(si.w, k)))
    pok = dc >= -PRICE_TOL
    if not pok:
        issues.append(f"calendar in prices: min c_j - c_i = {dc:.3g}")
    return PairReport(i, j, vw, kw, asym_ok, pok, issues)


def verify_surface(slices, T) -> dict:
    """slices sorted by maturity T. Returns per-slice and per-pair reports plus counts."""
    order = np.argsort(np.asarray(T, dtype=float), kind="stable")
    sl = [slices[i] for i in order]
    Ts = [float(T[i]) for i in order]
    sreps = [check_slice(s, t) for s, t in zip(sl, Ts)]
    preps = []
    for a in range(len(sl) - 1):
        if Ts[a + 1] - Ts[a] < 1e-12:   # same maturity (e.g. two roots): not a calendar pair
            continue
        preps.append(check_pair(sl[a], sl[a + 1], int(order[a]), int(order[a + 1])))
    return {
        "slices": sreps, "pairs": preps,
        "butterfly_fail": sum(1 for r in sreps if any(x.startswith("butterfly") or "wing" in x or "Lee" in x
                                                         or "positive" in x for x in r.issues)),
        "calendar_fail": sum(1 for r in preps if r.issues),
        "price_fail": sum(1 for r in sreps if not r.price_ok) + sum(1 for r in preps if not r.price_ok),
        "worst_g": min((r.min_g for r in sreps), default=np.nan),
        "worst_calendar_rel": min((r.worst_rel for r in preps), default=np.nan),
        "ok": all(r.ok for r in sreps) and all(not r.issues for r in preps),
    }
