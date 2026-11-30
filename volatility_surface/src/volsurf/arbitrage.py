"""Static-arbitrage certificates for raw SVI slices (and therefore for SSVI slices, which are
raw SVI through ``SSVISlice.to_raw``). Used by the SVI refinement and by the final surface check.

Notation: x = k - m, R = sqrt(x^2 + sigma^2),
    w = a + b (rho x + R),   w' = b (rho + x / R),   w'' = b sigma^2 / R^3 >= 0,
right / left wing slopes s_R = b (1 + rho), s_L = b (1 - rho).

Each check splits the real line into a finite range, searched densely with a bounded scalar
minimiser around every sampled local minimum, and two tails on which the property is *proved*
by the explicit bounds below. Reflection k -> -k with (rho, m) -> (-rho, -m) maps the left wing
onto the right one and leaves g unchanged, so only the right wing is derived.

Butterfly (g >= 0), right tail
------------------------------
For x > 0: R - x = sigma^2 / (R + x) in (0, sigma^2 / (2x)], so w >= A := s_R k + c_R with
c_R = a - s_R m; and once w' >= 0 (always for rho >= 0; for rho < 0 when x >= |rho| sigma /
sqrt(1 - rho^2)), 0 <= w' <= s_R. Dropping w''/2 >= 0, with q = k w' / (2w) and k > 0:
    q <= s_R k / (2A) =: q+,  and q+ <= 1/2 when c_R >= 0,
so for q+ <= 1 (then (1 - q)^2 >= (1 - q+)^2 for every q <= q+):
    g >= (1 - Q)^2 - s_R^2 / (4A) - s_R^2 / 16,   Q = q+ if c_R < 0, else 1/2.
Q is non-increasing and A increasing in k, so the bound is non-decreasing: the first k where it
is positive certifies the whole tail. It tends to 1/4 - s_R^2/16 > 0 under Lee's bound s_R < 2.

Calendar (w_hi >= w_lo), right tail
-----------------------------------
For k > max(m_lo, m_hi): w_hi >= A_hi and w_lo <= A_lo + b_lo sigma_lo^2 / (2 (k - m_lo)), so
    w_hi - w_lo >= (s_hi - s_lo) k + (c_hi - c_lo) - b_lo sigma_lo^2 / (2 (k - m_lo)),
non-decreasing in k when s_hi >= s_lo. It is eventually positive iff s_hi > s_lo, or the slopes
are equal and c_hi > c_lo; anything else gets no certificate (gap -inf).
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize_scalar

from .svi import SVIRaw

LEE_MARGIN = 1e-6   # wing slopes b (1 +- rho) <= 2 (1 - LEE_MARGIN)
_MAX_DOUBLINGS = 200


def as_raw(s) -> SVIRaw:
    return s if isinstance(s, SVIRaw) else s.to_raw()


def _mirror(p: SVIRaw) -> SVIRaw:
    return SVIRaw(p.a, p.b, -p.rho, -p.m, p.sigma)


def _refined_min(f, grid: np.ndarray, n_refine: int = 50) -> tuple[float, float]:
    v = f(grid)
    v = np.where(np.isnan(v), -np.inf, v)
    i0 = int(np.argmin(v))
    best_v, best_k = float(v[i0]), float(grid[i0])
    idx = np.where((v[1:-1] <= v[:-2]) & (v[1:-1] <= v[2:]))[0] + 1
    for i in idx[np.argsort(v[idx])][:n_refine]:
        r = minimize_scalar(lambda x: float(f(np.array([x]))[0]), bounds=(grid[i - 1], grid[i + 1]),
                            method="bounded", options={"xatol": 1e-12})
        if np.isfinite(r.fun) and r.fun < best_v:
            best_v, best_k = float(r.fun), float(r.x)
    return best_v, best_k


def _search_grid(lo: float, hi: float, centres) -> np.ndarray:
    """Dense grid on [lo, hi]: uniform, log-spaced from 0 outward, and fine around each
    (centre, scale) bend."""
    parts = [np.linspace(lo, hi, 4001), np.linspace(-0.5, 0.5, 201), [0.0]]
    if hi > 1e-3:
        parts.append(np.geomspace(1e-3, hi, 400))
    if lo < -1e-3:
        parts.append(-np.geomspace(1e-3, -lo, 400))
    for c, s in centres:
        parts.append(np.linspace(c - 20.0 * s, c + 20.0 * s, 2001))
    g = np.unique(np.concatenate(parts))
    return g[(g >= lo) & (g <= hi)]


def lee_ok(p: SVIRaw) -> bool:
    return p.b > 0 and abs(p.rho) < 1 and p.sigma > 0 and p.b * (1 + abs(p.rho)) <= 2.0 * (1 - LEE_MARGIN)


# ----------------------------------------------------------------------------- butterfly
def _g_tail_start(p: SVIRaw) -> float:
    """k beyond which g > 0 is proved on the right wing (inf if no certificate)."""
    s = p.b * (1 + p.rho)
    if not (0 < s < 2):
        return np.inf
    c = p.a - s * p.m
    k = max(0.0, p.m, (-2.0 * c / s) if c < 0 else 0.0)
    if p.rho < 0:
        k = max(k, p.m + abs(p.rho) * p.sigma / np.sqrt(1 - p.rho**2))
    step = max(1.0, abs(k), p.sigma)
    for _ in range(_MAX_DOUBLINGS):
        A = s * k + c
        if k > 0 and A > 0:
            Q = s * k / (2 * A) if c < 0 else 0.5
            if Q <= 1 and (1 - Q) ** 2 - s * s / (4 * A) - s * s / 16 > 0:
                return k
        k += step
        step *= 2.0
    return np.inf


def butterfly_min_g(s) -> tuple[float, float]:
    """(m, k): m >= 0 iff g >= 0 at every real k (butterfly free).

    m is the minimum of g over the searched finite range, where k is its argmin; beyond that
    range g > 0 is proved but not minimised, so m is a sign certificate, not the global infimum
    (which may be approached far out in a wing). -inf if Lee's bound or w > 0 fails, or no tail
    certificate exists."""
    p = as_raw(s)
    if not lee_ok(p) or p.min_variance <= 0:
        return -np.inf, np.nan
    K_r, K_l = _g_tail_start(p), _g_tail_start(_mirror(p))
    if not (np.isfinite(K_r) and np.isfinite(K_l)):
        return -np.inf, np.nan
    return _refined_min(p.g, _search_grid(-K_l, K_r, [(p.m, max(p.sigma, 1e-8))]))


# ----------------------------------------------------------------------------- calendar
def _cal_tail_start(lo: SVIRaw, hi: SVIRaw) -> float:
    """k beyond which w_hi - w_lo > 0 is proved on the right wing (inf if no certificate)."""
    s_lo, s_hi = lo.b * (1 + lo.rho), hi.b * (1 + hi.rho)
    ds = s_hi - s_lo
    dc = (hi.a - s_hi * hi.m) - (lo.a - s_lo * lo.m)
    if ds < 0 or (ds == 0 and dc <= 0):
        return np.inf
    k0 = max(lo.m, hi.m)
    step = max(1.0, lo.sigma, hi.sigma)
    k = k0 + step
    for _ in range(_MAX_DOUBLINGS):
        if ds * k + dc - lo.b * lo.sigma**2 / (2 * (k - lo.m)) > 0:
            return k
        k += step
        step *= 2.0
    return np.inf


def calendar_gap(lo, hi, scale: float | None = None) -> tuple[float, float]:
    """(m, k): m >= 0 iff w_hi(k) >= w_lo(k) at every real k (no calendar arbitrage).

    m is min (w_hi - w_lo) / scale over the searched finite range (scale defaults to w_lo(0)),
    reached at k; beyond that range the difference is proved positive. -inf when a tail cannot
    be certified."""
    a, b = as_raw(lo), as_raw(hi)
    scale = float(a.w(0.0)) if scale is None else scale
    K_r, K_l = _cal_tail_start(a, b), _cal_tail_start(_mirror(a), _mirror(b))
    if not (np.isfinite(K_r) and np.isfinite(K_l)):
        return -np.inf, np.nan
    grid = _search_grid(-K_l, K_r, [(a.m, max(a.sigma, 1e-8)), (b.m, max(b.sigma, 1e-8))])
    return _refined_min(lambda k: (b.w(k) - a.w(k)) / scale, grid)


def check_surface(slices) -> dict:
    """Butterfly and calendar certificates for a surface of raw SVI and/or SSVI slices sorted by
    maturity (all k, tails proved)."""
    min_g = [butterfly_min_g(s)[0] for s in slices]
    gaps = [calendar_gap(a, b)[0] for a, b in zip(slices[:-1], slices[1:])]
    crossings = [(i, i + 1) for i, g in enumerate(gaps) if g < 0]
    return {"min_g": min_g, "butterfly_free": all(m >= 0 for m in min_g), "calendar_gaps": gaps,
            "calendar_crossings": crossings, "calendar_free": not crossings}
