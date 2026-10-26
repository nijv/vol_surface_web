"""Raw SVI smile (Gatheral 2004): model, per-expiry calibration and butterfly check.

Total implied variance at a fixed maturity, as a function of k = ln(K / F):

    w(k) = a + b * ( rho * (k - m) + sqrt((k - m)^2 + sigma^2) )

  a      overall level of variance
  b      angle between the wings (how steep the smile is)
  rho    rotation / skew (rho < 0: puts richer than calls, typical for equities)
  m      horizontal shift
  sigma  ATM curvature (smoothness of the vertex)

Domain: b >= 0, |rho| < 1, sigma > 0, a + b*sigma*sqrt(1 - rho^2) >= 0 (w >= 0 everywhere).

Butterfly arbitrage (Gatheral & Jacquier 2014): a smile is free of butterfly arbitrage
(its risk-neutral density is non-negative) iff g(k) >= 0 for all k, with

    g(k) = (1 - k w' / (2w))^2 - (w')^2 / 4 * (1/w + 1/4) + w'' / 2.

The calibration penalises g(k) < 0 on a grid (Gatheral & Jacquier, section 5.2), and the
final smile is checked again and the result reported. The penalty makes arbitrage
unlikely but does not *guarantee* it is absent; guaranteed arbitrage-free smiles and
surfaces (SSVI / eSSVI) are the next step.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from scipy.optimize import least_squares


@dataclass(frozen=True)
class SVIRaw:
    a: float
    b: float
    rho: float
    m: float
    sigma: float

    def w(self, k):
        x = np.asarray(k, dtype=float) - self.m
        return self.a + self.b * (self.rho * x + np.sqrt(x * x + self.sigma**2))

    def dw(self, k):
        x = np.asarray(k, dtype=float) - self.m
        return self.b * (self.rho + x / np.sqrt(x * x + self.sigma**2))

    def d2w(self, k):
        x = np.asarray(k, dtype=float) - self.m
        return self.b * self.sigma**2 / (x * x + self.sigma**2) ** 1.5

    def implied_vol(self, k, T: float):
        return np.sqrt(np.maximum(self.w(k), 0.0) / T)

    @property
    def min_variance(self) -> float:
        return self.a + self.b * self.sigma * np.sqrt(1.0 - self.rho**2)

    def is_valid(self) -> bool:
        return self.b >= 0 and abs(self.rho) < 1 and self.sigma > 0 and self.min_variance >= 0

    def satisfies_lee_bounds(self) -> bool:
        """Roger Lee moment formula: wing slopes of w must not exceed 2."""
        return self.b * (1.0 + abs(self.rho)) <= 2.0 + 1e-12

    def g(self, k):
        k = np.asarray(k, dtype=float)
        w, dw, d2w = self.w(k), self.dw(k), self.d2w(k)
        with np.errstate(divide="ignore", invalid="ignore"):
            return (1.0 - k * dw / (2.0 * w)) ** 2 - 0.25 * dw**2 * (1.0 / w + 0.25) + 0.5 * d2w

    def min_g(self, k_grid) -> float:
        """Smallest g(k) on a grid (negative = butterfly arbitrage somewhere)."""
        g = np.where(self.w(k_grid) > 0, self.g(k_grid), -1.0)
        return float(np.min(g))

    def to_dict(self) -> dict:
        return asdict(self)


def fit_svi(k, iv, weight, T: float, loss: str = "soft_l1") -> SVIRaw:
    """Weighted least-squares fit of a raw SVI smile in implied-vol space.

    residual_i = weight_i * (sigma_SVI(k_i) - sigma_mid_i)

    The 5-parameter problem has local minima, so it is started from a small grid of
    (m, sigma) guesses and the best solution is kept. Two penalties are added: one keeps
    the minimum variance non-negative, one pushes g(k) >= 0 (no butterfly arbitrage) on a
    grid that extends beyond the quoted strikes, where unconstrained fits tend to misbehave.
    """
    k, iv, weight = (np.asarray(x, dtype=float) for x in (k, iv, weight))
    w_mkt = iv**2 * T
    w_atm = float(np.interp(0.0, k, w_mkt))
    span = max(k.max() - k.min(), 1e-2)
    k_grid = np.linspace(k.min() - span, k.max() + span, 201)

    def residuals(x):
        p = SVIRaw(*x)
        r = weight * (p.implied_vol(k, T) - iv)
        pen_var = 1e3 * max(0.0, -p.min_variance) / max(w_atm, 1e-8)
        pen_butterfly = 1e3 * np.maximum(-p.g(k_grid), 0.0)
        return np.concatenate([r, [pen_var], np.nan_to_num(pen_butterfly, nan=1e3)])

    lower = [-max(w_mkt.max(), 1e-4), 1e-6, -0.999, k.min() - span, 1e-4]
    upper = [max(w_mkt.max(), 1e-4), 2.0, 0.999, k.max() + span, 2.0 * span + 0.5]

    best = None
    for m0 in (-0.25 * span, 0.0, 0.25 * span):
        for s0 in (0.05 * span, 0.2 * span, 0.5 * span):
            b0 = 0.1 * max(np.sqrt(w_atm), 0.05)
            x0 = np.clip([0.5 * w_atm, b0, -0.5, m0, s0], lower, upper)
            r = least_squares(residuals, x0, bounds=(lower, upper), loss=loss, f_scale=1.0, max_nfev=2000)
            if best is None or r.cost < best.cost:
                best = r
    return SVIRaw(*best.x)
