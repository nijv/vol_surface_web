import sys
from pathlib import Path

import numpy as np
import pandas as pd

from volsurf import Config, fit_smiles
from volsurf.arbitrage import butterfly_min_g, calendar_gap, check_surface
from volsurf.essvi import SSVISlice
from volsurf.essvi import calendar_gap as essvi_calendar_gap
from volsurf.refine import _cost_grad, _g_jac, _pack, _unpack, _w_jac
from volsurf.svi import SVIRaw

sys.path.insert(0, str(Path(__file__).parents[1] / "benchmarks"))
from arbitrage_verifier import verify_surface  # noqa: E402


def test_butterfly_certificate_agrees_with_brute_force():
    rng = np.random.default_rng(1)
    k = np.concatenate([np.linspace(-30, 30, 300001), np.geomspace(30, 1e4, 5000), -np.geomspace(30, 1e4, 5000)])
    n = 0
    for _ in range(150):
        p = SVIRaw(rng.uniform(-0.05, 0.1), rng.uniform(0.01, 1.0), rng.uniform(-0.99, 0.99),
                   rng.uniform(-0.5, 0.5), rng.uniform(0.005, 0.5))
        if p.min_variance <= 0 or p.b * (1 + abs(p.rho)) > 1.99:
            continue
        n += 1
        assert (butterfly_min_g(p)[0] >= 0) == (np.nanmin(p.g(k)) >= -1e-12)
    assert n > 50
    # Gatheral & Jacquier (2014), eq. (5.1): a raw SVI smile with butterfly arbitrage
    assert butterfly_min_g(SVIRaw(-0.0410, 0.1331, 0.3060, 0.3586, 0.4153))[0] < 0


def test_calendar_certificate_agrees_with_essvi_check():
    rng = np.random.default_rng(2)
    for _ in range(300):
        th = rng.uniform(0.001, 0.5)
        a = SSVISlice(th, rng.uniform(0.05, 1.5) * np.sqrt(th), rng.uniform(-0.95, 0.95))
        b = SSVISlice(th * rng.uniform(0.95, 1.5), a.psi * rng.uniform(1.0, 1.5),
                      float(np.clip(a.rho + rng.normal(0, 0.1), -0.99, 0.99)))
        assert (calendar_gap(a, b)[0] >= 0) == (essvi_calendar_gap(a, b)[0] >= 0)


def test_equal_slopes_need_a_higher_intercept():
    a = SVIRaw(0.01, 0.1, -0.3, 0.0, 0.1)
    assert calendar_gap(a, SVIRaw(0.011, 0.1, -0.3, 0.0, 0.1))[0] >= 0
    assert calendar_gap(a, SVIRaw(0.01, 0.1, -0.3, 0.0, 0.1))[0] == -np.inf


def test_analytic_jacobians_match_finite_differences():
    rng = np.random.default_rng(3)
    k = np.linspace(-1, 1, 17)
    for _ in range(50):
        p = SVIRaw(rng.uniform(0.005, 0.05), rng.uniform(0.02, 0.5), rng.uniform(-0.9, 0.9),
                   rng.uniform(-0.2, 0.2), rng.uniform(0.02, 0.4))
        th = float(p.w(0.0))
        x = _pack(p, th)
        from volsurf.refine import _dp_dx
        for f, jac in ((lambda y: _unpack(y, th).g(k), _g_jac), (lambda y: _unpack(y, th).w(k), _w_jac)):
            J = jac(_unpack(x, th), k)[1] * _dp_dx(x, th)
            Jfd = np.array([(f(x + h) - f(x - h)) / 2e-6 for h in np.eye(5) * 1e-6]).T
            assert np.allclose(J, Jfd, rtol=1e-6, atol=1e-6 * max(1.0, np.abs(J).max()))
    from volsurf.essvi import SliceData
    from volsurf.refine import _cost
    T, kk = 0.2, np.linspace(-0.3, 0.3, 11)
    d = SliceData(T, kk, np.sqrt(p.w(kk) / T) * 1.01, np.full(11, 20.0), np.array([]), np.array([]))
    xa = x + 0.05
    g = _cost_grad(_unpack(x, th), d, "soft_l1", xa, x, 0.3, th)
    gfd = np.array([(_cost(_unpack(x + h, th), d, "soft_l1", xa, x + h, 0.3)
                     - _cost(_unpack(x - h, th), d, "soft_l1", xa, x - h, 0.3)) / 2e-6 for h in np.eye(5) * 1e-6])
    assert np.allclose(g, gfd, rtol=1e-5, atol=1e-5)


def test_refined_surface_is_arbitrage_free_and_tighter(synthetic):
    _, chain = synthetic
    pure = fit_smiles(chain, Config.from_dict({"fit": {"refine": "none"}}))
    res = fit_smiles(chain)
    s, s0 = res.summary(), pure.summary()
    assert res.method.startswith("svi") and (s["slice_model"] == "svi").sum() >= len(s) // 2
    assert res.arbitrage_free and check_surface(res.params)["calendar_free"]
    v = verify_surface(res.params, [f.T for f in res.fits])          # independent verifier
    assert v["ok"], (v["butterfly_fail"], v["calendar_fail"], v["price_fail"])
    assert s["rmse_iv_bp"].max() < s0["rmse_iv_bp"].max() and s["pct_within_ba"].median() >= s0["pct_within_ba"].median()
    # every slice is published as raw SVI parameters; eSSVI fits also carry their backbone
    assert s[["svi_a", "svi_b", "svi_rho", "svi_m", "svi_sigma", "essvi_theta"]].notna().all().all()


def test_refinement_never_harms_an_expiry(synthetic):
    from volsurf.refine import HARM_ALLOWANCE, HARM_RATIO, _cost
    from volsurf.pipeline import _slice_data
    _, chain = synthetic
    res = fit_smiles(chain)
    data = [d for _, _, d in _slice_data(res.market)]
    for f, d in zip(res.fits, data):
        assert _cost(f.params, d, "soft_l1") <= HARM_RATIO * _cost(f.backbone, d, "soft_l1") + HARM_ALLOWANCE * len(d.k)


def test_same_day_am_expiry_dropped():
    from volsurf.preprocessing import CleaningReport, basic_filters
    q = pd.DataFrame({"expiry": ["2026-06-19"] * 2 + ["2026-07-17"], "strike": [5000.0] * 3,
                      "option_type": ["C"] * 3, "bid": [10.0] * 3, "ask": [11.0] * 3,
                      "settlement": ["AM", "PM", "AM"], "root": ["SPX", "SPXW", "SPX"]})
    from volsurf.data import OptionChain
    ch = OptionChain("SPX", 5000.0, "2026-03-02 10:00", q)
    report = CleaningReport()
    out = basic_filters(ch, Config().cleaning, report)
    assert list(out["root"]) == ["SPXW", "SPX"] and report.dropped["am_same_day_as_pm"] == 1


def _surface_inputs(synthetic):
    from volsurf.pipeline import _slice_data
    from volsurf.preprocessing import build_market_data
    md = build_market_data(synthetic[1])
    data = [d for _, _, d in _slice_data(md)]
    return data, [True] * len(data)


def test_variant_steps_down_at_once(synthetic, monkeypatch):
    from volsurf import refine
    data, eligible = _surface_inputs(synthetic)
    # the published refined variant now harms an expiry: pure eSSVI at once, streak reset
    monkeypatch.setattr(refine, "_harmless_one", lambda *a: False)
    _, method, streak = refine.fit_surface(data, eligible, previous_method="svi_capped", streak=2)
    assert method == "essvi" and streak == 0


def test_variant_promoted_only_after_a_streak(synthetic, monkeypatch):
    from volsurf import refine
    data, eligible = _surface_inputs(synthetic)
    monkeypatch.setattr(refine, "_harmless_one", lambda *a: True)
    monkeypatch.setattr(refine, "PROMOTE_MARGIN", 0.0)       # count any gain of the refined variant
    _, m, s = refine.fit_surface(data, eligible, previous_method="essvi", streak=0)
    assert (m, s) == ("essvi", 1)
    _, m, s = refine.fit_surface(data, eligible, previous_method="essvi", streak=2)
    assert (m, s) == ("svi_capped", 0)
    # not clearly cheaper: the streak resets
    monkeypatch.setattr(refine, "PROMOTE_MARGIN", 0.99)
    _, m, s = refine.fit_surface(data, eligible, previous_method="essvi", streak=2)
    assert (m, s) == ("essvi", 0)


def test_a_removed_variant_in_stored_state_is_a_first_fit(synthetic):
    """Records saved before "svi_lookahead" was removed still name it: treated as a first fit."""
    from volsurf import refine
    data, eligible = _surface_inputs(synthetic)
    _, m_first, _ = refine.fit_surface(data, eligible)
    _, m, s = refine.fit_surface(data, eligible, previous_method="svi_lookahead", streak=2)
    assert m == m_first and m in refine.METHODS and s == 0


def test_variant_and_streak_carried_between_refreshes(synthetic):
    _, chain = synthetic
    first = fit_smiles(chain)
    again = fit_smiles(chain, previous=first)
    assert again.method == first.method                    # same data: no switch
    s = again.summary()
    assert (s["k_quoted_min"] < 0).all() and (s["k_quoted_max"] > 0).all()
    assert (s["strike_quoted_min"] < s["forward"]).all() and (s["strike_quoted_max"] > s["forward"]).all()


def test_early_exit_picks_the_same_variant_as_full_evaluation(synthetic, monkeypatch):
    """Abandoning a variant at its first harmful expiry must give the decision of _harmless on
    the complete surface. Checked with the default thresholds and with strict ones that make
    refined variants fail."""
    from volsurf import refine
    from volsurf.essvi import fit_essvi
    data, eligible = _surface_inputs(synthetic)
    for ratio, allowance in ((refine.HARM_RATIO, refine.HARM_ALLOWANCE), (1.0, 0.0)):
        monkeypatch.setattr(refine, "HARM_RATIO", ratio)
        monkeypatch.setattr(refine, "HARM_ALLOWANCE", allowance)
        fits, method, _ = refine.fit_surface(data, eligible)
        backbone = fit_essvi(data)
        params = [b.params for b in backbone]
        expected = "essvi"
        for m in refine.METHODS[:-1]:
            full = fit_essvi(data, refine=refine.make_refiner(eligible, params), backbone=backbone)
            if refine._harmless(full, backbone, data, "soft_l1"):
                expected = m
                break
        assert method == expected
        if method != "essvi":
            k = np.linspace(-0.5, 0.5, 101)
            assert all(np.array_equal(a.final.w(k), b.final.w(k)) for a, b in zip(fits, full))
