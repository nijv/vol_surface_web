"""The independent arbitrage verifier (benchmarks/arbitrage_verifier.py): it must catch known
arbitrage, pass known arbitrage-free surfaces, and pass every surface the package fits."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1] / "benchmarks"))
from arbitrage_verifier import Raw, check_pair, check_slice, to_raw, verify_surface  # noqa: E402

from volsurf import Config, fit_smiles  # noqa: E402


class SSVI:
    def __init__(self, theta, psi, rho):
        self.theta, self.psi, self.rho = theta, psi, rho

    def w(self, k):
        k = np.asarray(k, dtype=float)
        pk = self.psi * k / self.theta
        return 0.5 * self.theta * (1 + self.rho * pk + np.sqrt((pk + self.rho) ** 2 + 1 - self.rho**2))


def test_ssvi_to_raw_identity():
    s = SSVI(0.03, 0.2, -0.6)
    k = np.linspace(-4, 4, 801)
    assert np.allclose(to_raw(s).w(k), s.w(k), rtol=1e-12, atol=1e-15)


def test_power_law_ssvi_surface_passes():
    # Gatheral-Jacquier power-law SSVI with eta(1+|rho|) <= 2 (Thm 4.2 sufficient condition), gamma = 0.5
    rho, eta, gamma = -0.7, 1.1, 0.5
    T = np.array([0.02, 0.1, 0.25, 0.5, 1.0, 2.0])
    theta = 0.04 * T
    phi = eta / (theta**gamma * (1 + theta) ** (1 - gamma))
    sl = [SSVI(t, t * p, rho) for t, p in zip(theta, phi)]
    rep = verify_surface(sl, T)
    assert rep["ok"], [r.issues for r in rep["slices"]] + [p.issues for p in rep["pairs"]]


def test_gatheral_jacquier_butterfly_example_fails():
    # Gatheral & Jacquier (2014), section 2: raw SVI with butterfly arbitrage
    s = Raw(a=-0.0410, b=0.1331, rho=0.3060, m=0.3586, sigma=0.4153)
    r = check_slice(s, 1.0)
    assert r.min_g < 0 and not r.ok
    assert any("butterfly" in x for x in r.issues)


def test_crossing_slices_fail():
    a = Raw(0.02, 0.1, -0.5, 0.0, 0.2)
    b = Raw(0.025, 0.05, -0.5, 0.0, 0.2)   # higher ATM-ish but flatter wings: crosses in the wings
    p = check_pair(a, b)
    assert p.issues and p.worst_rel < 0 and not p.asym_ok


def test_crossing_near_money_only_fails():
    a = Raw(0.02, 0.1, -0.5, 0.0, 0.2)
    b = Raw(0.0195, 0.1, -0.5, 0.0, 0.2)   # parallel shift down: same slopes, lower intercepts
    p = check_pair(a, b)
    assert p.issues and not p.asym_ok


def test_lee_bound_violation_fails():
    s = Raw(0.01, 1.5, 0.5, 0.0, 0.1)   # right slope 2.25 > 2
    r = check_slice(s, 1.0)
    assert not r.lee_ok and not r.ok
    assert r.wing_g_limits[0] < 0


def test_lee_bound_equality_fails():
    s = Raw(0.01, 1.0, 1.0 - 1e-15, 0.0, 0.1)
    assert not check_slice(s, 1.0).lee_ok


def test_benign_svi_passes():
    s = Raw(0.01, 0.1, -0.6, 0.0, 0.2)
    r = check_slice(s, 0.5)
    assert r.ok, r.issues


def test_numeric_fallback_object():
    class Flat:
        def w(self, k):
            return 0.04 + 0 * np.asarray(k, dtype=float)
    r = check_slice(Flat(), 1.0)
    assert r.ok and abs(r.min_g - (1 - 0)) < 1.0


def test_price_space_detects_gj_butterfly():
    # the independent price-space check must also see the negative density of the GJ example
    s = Raw(a=-0.0410, b=0.1331, rho=0.3060, m=0.3586, sigma=0.4153)
    r = check_slice(s, 1.0)
    assert not r.price_ok


def test_price_space_detects_calendar_crossing():
    a = Raw(0.02, 0.1, -0.5, 0.0, 0.2)
    b = Raw(0.0195, 0.1, -0.5, 0.0, 0.2)
    assert not check_pair(a, b).price_ok


def test_package_essvi_passes_verifier(synthetic):
    res = fit_smiles(synthetic[1])
    rep = verify_surface(res.params, [f.T for f in res.fits])
    assert rep["ok"], [r.issues for r in rep["slices"]] + [p.issues for p in rep["pairs"]]


def test_verifier_catches_raw_svi_arbitrage_on_synthetic(synthetic):
    # raw SVI per expiry on the same market crosses between expiries (see README)
    cfg = Config()
    cfg.fit.model = "svi"
    res = fit_smiles(synthetic[1], cfg)
    rep = verify_surface(res.params, [f.T for f in res.fits])
    assert not rep["ok"] and rep["calendar_fail"] >= 1
