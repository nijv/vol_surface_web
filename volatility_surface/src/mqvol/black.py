"""Black-76 pricing on the forward and a vectorised implied-volatility solver.

All pricing is done on the *forward*:

    C = DF * (F * N(d1) - K * N(d2)),   d1,2 = -k / s +/- s / 2,

with ``k = ln(K / F)`` the log-forward moneyness and ``s = sigma * sqrt(T)`` the total
implied standard deviation (``w = s**2`` is the total implied variance). Working in
(k, w) instead of (K, sigma) keeps rates and dividends out of the smile model: they are
entirely captured by F and DF, which we imply from put-call parity.
"""
from __future__ import annotations

import numpy as np
from scipy.special import ndtr

SQRT_2PI = np.sqrt(2.0 * np.pi)


def norm_pdf(x):
    return np.exp(-0.5 * np.square(x)) / SQRT_2PI


def _d1_d2(k, s):
    with np.errstate(divide="ignore", invalid="ignore"):
        d1 = -k / s + 0.5 * s
    return d1, d1 - s


def normalized_call(k, w):
    """Undiscounted call price divided by the forward: c(k, w) = N(d1) - e^k N(d2)."""
    k = np.asarray(k, dtype=float)
    s = np.sqrt(np.maximum(np.asarray(w, dtype=float), 0.0))
    d1, d2 = _d1_d2(k, s)
    intrinsic = np.maximum(1.0 - np.exp(k), 0.0)
    return np.where(s > 0, ndtr(d1) - np.exp(k) * ndtr(d2), intrinsic)


def black_price(F, K, T, sigma, is_call, df=1.0):
    """Discounted Black-76 price. ``is_call`` may be a bool or a boolean array."""
    F, K, T, sigma = (np.asarray(x, dtype=float) for x in (F, K, T, sigma))
    k = np.log(K / F)
    c = normalized_call(k, np.square(sigma) * T)
    p = c - (1.0 - np.exp(k))  # put-call parity
    return df * F * np.where(is_call, c, p)


def black_vega(F, K, T, sigma, df=1.0):
    """dPrice / dSigma (discounted)."""
    F, K, T, sigma = (np.asarray(x, dtype=float) for x in (F, K, T, sigma))
    d1, _ = _d1_d2(np.log(K / F), sigma * np.sqrt(T))
    return df * F * norm_pdf(d1) * np.sqrt(T)


def implied_total_std(k, price_norm, is_call, tol=1e-12, max_iter=100):
    """Vectorised implied total standard deviation ``s = sigma * sqrt(T)``.

    ``price_norm`` is the undiscounted price divided by the forward, P / (DF * F).
    Returns NaN where the price violates the no-arbitrage bounds (below intrinsic or
    above the upper bound), because no volatility can reproduce it.

    Safeguarded Newton: a Newton step is taken when it stays inside the current bracket,
    otherwise we bisect. Plain Newton can diverge in the wings; this cannot.
    Puts are converted to calls by put-call parity so one solver handles both.
    """
    k = np.atleast_1d(np.asarray(k, dtype=float))
    p = np.atleast_1d(np.asarray(price_norm, dtype=float))
    is_call = np.broadcast_to(np.asarray(is_call, dtype=bool), k.shape)
    ek = np.exp(k)
    c = np.where(is_call, p, p + (1.0 - ek))
    intrinsic = np.maximum(1.0 - ek, 0.0)
    valid = (c > intrinsic + 1e-14) & (c < 1.0 - 1e-14) & np.isfinite(c)

    lo = np.full_like(c, 1e-8)
    hi = np.full_like(c, 10.0)
    s = np.clip(np.sqrt(2.0 * np.abs(k)) + 0.1, lo, hi)          # rough starting guess
    s = np.where(np.abs(k) < 0.05, np.clip(c * SQRT_2PI, 1e-4, 5.0), s)  # ATM: Brenner-Subrahmanyam

    for _ in range(max_iter):
        d1, d2 = _d1_d2(k, s)
        f = ndtr(d1) - ek * ndtr(d2) - c
        hi = np.where(f > 0, s, hi)  # price is increasing in s
        lo = np.where(f <= 0, s, lo)
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            s_new = s - f / norm_pdf(d1)
        bad = ~np.isfinite(s_new) | (s_new <= lo) | (s_new >= hi)
        s_new = np.where(bad, 0.5 * (lo + hi), s_new)
        done = np.all(np.abs(s_new - s)[valid] < tol) if valid.any() else True
        s = s_new
        if done:
            break
    return np.where(valid, s, np.nan)


def implied_vol(price, F, K, T, is_call, df=1.0):
    """Implied Black volatility from a discounted option price."""
    price, F, K, T, df = (np.asarray(x, dtype=float) for x in (price, F, K, T, df))
    return implied_total_std(np.log(K / F), price / (df * F), is_call) / np.sqrt(T)
