import numpy as np
import pytest

from volsurf import Config, SSVISlice, check_surface, fit_smiles
from volsurf.essvi import SliceData, fit_essvi


def _truth_error_bp(prov, res):
    truth = prov.true_implied_vol()
    truth["e"] = truth["expiry"].dt.tz_localize(None)
    errs = []
    for f in res.fits:
        t = truth[(truth["e"] == f.expiry_dt.tz_localize(None).normalize()) & (truth["option_type"] == "C")]
        k = np.log(t["strike"] / t["forward"]).to_numpy()
        sel = np.abs(k) < 0.5 * f.atm_vol * np.sqrt(f.T)  # within half a standard deviation
        errs.append(np.sqrt(np.mean((f.implied_vol(k[sel]) - t["iv"].to_numpy()[sel]) ** 2)))
    return 1e4 * np.max(errs)


def test_raw_svi_equivalence():
    s = SSVISlice(theta=0.02, psi=0.15, rho=-0.5)
    k = np.linspace(-1.5, 1.5, 301)
    assert np.allclose(s.to_raw().w(k), s.w(k), rtol=1e-12, atol=1e-14)


def test_analytic_g_matches_finite_differences():
    s = SSVISlice(theta=0.01, psi=0.12, rho=-0.7)
    k, h = np.linspace(-1.0, 1.0, 101), 1e-4
    w = s.w(k)
    dw = (s.w(k + h) - s.w(k - h)) / (2 * h)
    d2w = (s.w(k + h) - 2 * w + s.w(k - h)) / h**2
    g_fd = (1 - k * dw / (2 * w)) ** 2 - dw**2 / 4 * (1 / w + 0.25) + d2w / 2
    assert np.allclose(s.g(k), g_fd, atol=1e-5)


def test_butterfly_conditions_imply_positive_density():
    rng = np.random.default_rng(0)
    k = np.linspace(-3, 3, 1201)
    for _ in range(300):
        theta, rho = rng.uniform(1e-4, 0.5), rng.uniform(-0.99, 0.99)
        m = 1 + abs(rho)
        psi = rng.uniform(0, min(4 / m, np.sqrt(4 * theta / m)))
        s = SSVISlice(theta, psi, rho)
        assert s.satisfies_butterfly_conditions() and s.min_g(k) >= -1e-10


def test_synthetic_surface_is_arbitrage_free(synthetic):
    res = fit_smiles(synthetic[1], Config.from_dict({"fit": {"refine": "none"}}))
    s = res.summary()
    assert res.model == "essvi" and len(s) >= 12
    assert res.arbitrage_free and all(p.satisfies_butterfly_conditions() for p in res.params)
    assert check_surface(res.params)["calendar_free"]
    # eSSVI has 3 parameters per expiry, so it fits the Heston smiles less tightly than raw SVI
    # (worst slice ~30 bp vs ~13 bp); see the README.
    assert s["rmse_iv_bp"].max() < 35
    assert s["pct_within_ba"].median() > 55


def test_close_to_heston_truth(synthetic):
    prov, chain = synthetic
    assert _truth_error_bp(prov, fit_smiles(chain)) < 30  # bp of vol near the money


def _toy_data(rng, n_quotes=3):
    """Increasing-maturity slices from a known eSSVI surface, with only `n_quotes` quotes each."""
    true = [SSVISlice(0.004 * i, 0.06 * i ** 0.6, -0.6) for i in range(1, 6)]
    out = []
    for i, s in enumerate(true):
        T = 0.1 * (i + 1)
        k = np.sort(rng.uniform(-0.15, 0.1, n_quotes))
        out.append(SliceData(T, k, s.implied_vol(k, T) + rng.normal(0, 0.003, n_quotes),
                             np.full(n_quotes, 50.0), np.array([]), np.array([])))
    return out


def test_fits_with_three_quotes_per_expiry():
    data = _toy_data(np.random.default_rng(1), n_quotes=3)
    fits = fit_essvi(data)
    assert not any(f.fallback for f in fits)
    assert check_surface([f.params for f in fits])["calendar_free"]


def test_ask_bounds_respected():
    data = _toy_data(np.random.default_rng(2), n_quotes=6)
    d = data[2]
    free = fit_essvi(data, ask_bounds=False)[2].params
    # an ask-only quote in the put wing, slightly below the free fit: the fit must respect it
    d.k_ask = np.array([-0.3])
    d.iv_ask = free.implied_vol(d.k_ask, d.T) - 0.003
    fits = fit_essvi(data, ask_bounds=True)
    assert fits[2].ask_bounds_used
    assert fits[2].params.implied_vol(d.k_ask, d.T)[0] <= d.iv_ask[0] + 1e-8
    assert check_surface([f.params for f in fits])["calendar_free"]


def test_inconsistent_ask_does_not_drag_the_smile():
    data = _toy_data(np.random.default_rng(2), n_quotes=6)
    d = data[2]
    free = fit_essvi(data, ask_bounds=False)[2].params
    # a stale ask far below the market: honouring it would wreck the fit, so it is ignored
    d.k_ask = np.array([-0.3])
    d.iv_ask = free.implied_vol(d.k_ask, d.T) - 0.05
    fit = fit_essvi(data, ask_bounds=True)[2]
    assert not fit.ask_bounds_used
    k = np.linspace(-0.15, 0.1, 11)
    assert np.allclose(fit.params.implied_vol(k, d.T), free.implied_vol(k, d.T), atol=1e-6)


def test_stability_weight_pulls_toward_previous():
    rng = np.random.default_rng(3)
    data = _toy_data(rng, n_quotes=5)
    base = [f.params for f in fit_essvi(data)]
    noisy = [SliceData(d.T, d.k, d.iv + rng.normal(0, 0.01, d.k.size), d.weight, d.k_ask, d.iv_ask) for d in data]
    free = [f.params for f in fit_essvi(noisy)]
    anchored = [f.params for f in fit_essvi(noisy, previous=base, stability_weight=1.0)]
    k = np.linspace(-0.2, 0.2, 21)

    def dist(a):
        return np.mean([np.abs(x.implied_vol(k, d.T) - y.implied_vol(k, d.T)).mean() for x, y, d in zip(a, base, data)])
    assert dist(anchored) < dist(free)
    assert check_surface(anchored)["calendar_free"]


def test_unknown_model_rejected(synthetic):
    cfg = Config()
    cfg.fit.model = "sabr"
    with pytest.raises(ValueError):
        fit_smiles(synthetic[1], cfg)


def test_calendar_gap_finds_crossing_between_grid_points():
    from volsurf.essvi import calendar_gap, crossing_grid
    a = SSVISlice(theta=0.0023327, psi=0.04797, rho=-0.4981)
    # b touches a near the money: tiny dip that a coarse grid can miss
    b = SSVISlice(theta=0.0023327 * (1 + 2e-6), psi=0.04797 * 1.02, rho=-0.4981)
    gap, k_at = calendar_gap(a, b)
    kk = np.linspace(-2, 2, 2_000_001)
    exact = np.min(b.w(kk) - a.w(kk)) / a.theta
    assert gap <= exact + 1e-12 and abs(gap - exact) < 1e-9
    assert gap < 0 and np.min(b.w(crossing_grid(a, b)) - a.w(crossing_grid(a, b))) / a.theta > gap


def test_calendar_gap_wings():
    from volsurf.essvi import calendar_gap
    a = SSVISlice(0.01, 0.1, -0.5)
    # equal wing slopes: no crossing iff both asymptote intercepts are strictly higher
    assert calendar_gap(a, SSVISlice(0.012, 0.1, -0.5))[0] >= 0
    assert calendar_gap(a, SSVISlice(0.01, 0.1, -0.5))[0] == -np.inf
    assert calendar_gap(a, SSVISlice(0.012, 0.1 * (1 - 1e-9), -0.5))[0] == -np.inf  # slope below
    # wing slopes strictly larger but a lower level: below a near the money
    b = SSVISlice(0.009, 0.1 * (1 + 1e-3), -0.5)
    gap, k_at = calendar_gap(a, b)
    assert gap < 0 and abs(k_at) < 1
    ok = SSVISlice(0.0102, 0.101, -0.5)
    assert calendar_gap(a, ok)[0] >= 0


def test_repair_raises_theta_until_no_crossing():
    from volsurf.essvi import _repair_calendar, calendar_gap
    a = SSVISlice(0.01, 0.1, -0.5)
    b = SSVISlice(0.0099, 0.12, -0.45)
    assert calendar_gap(a, b)[0] < 0
    r = _repair_calendar(a, b)
    assert calendar_gap(a, r)[0] >= 0 and r.psi == b.psi and r.rho == b.rho and r.theta > b.theta
    assert r.satisfies_butterfly_conditions()


def test_lee_bound_is_strict():
    assert not SSVISlice(1.0, 4.0 / 1.5, 0.5).satisfies_butterfly_conditions()


def test_slice_at_lee_bound_does_not_block_later_expiries():
    # High-vol long-dated name: the data push a slice to Lee's bound on the wing slope. Every
    # later expiry used to be infeasible (wing slopes had to rise strictly) and the whole
    # surface raised "calendar repair did not converge".
    data = []
    for T, atm in [(1.0, 1.3), (1.5, 1.25), (2.0, 1.2), (2.5, 1.2), (3.0, 1.2)]:
        k = np.linspace(-1.5, 1.5, 15)
        iv = np.sqrt((atm**2 * T + 1.95 * np.abs(k)) / T)
        data.append(SliceData(T, k, iv, np.full(15, 20.0), np.array([]), np.array([])))
    slices = [f.params for f in fit_essvi(data)]
    assert max(s.psi * (1 + abs(s.rho)) for s in slices) > 4 * (1 - 1e-5)  # the bound is reached
    rep = check_surface(slices)
    assert rep["calendar_free"] and rep["butterfly_free"]


def test_order_wings_is_exact():
    from volsurf.essvi import _order_wings, _wing_ok
    a = SSVISlice(0.04, 0.3, -0.6)
    for s in (SSVISlice(0.05, 0.3 * (1 - 1e-10), -0.6), SSVISlice(0.05, 0.31, -0.2), SSVISlice(2.0, 0.2, 0.9)):
        r = _order_wings(a, s)
        assert _wing_ok(a, r) and r.satisfies_butterfly_conditions() and r.theta >= a.theta


def test_surface_3d_plot(result, tmp_path):
    import matplotlib
    matplotlib.use("Agg")
    from volsurf.plots import plot_surface_3d
    out = tmp_path / "surface.png"
    fig = plot_surface_3d(result, path=out)
    assert out.stat().st_size > 50_000 and fig.get_facecolor()[:3] == (0.0, 0.0, 0.0)
