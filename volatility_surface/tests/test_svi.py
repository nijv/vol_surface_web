import numpy as np

from volsurf import Config, SVIRaw, fit_smiles, fit_svi


def test_fit_recovers_known_svi():
    true = SVIRaw(a=0.01, b=0.1, rho=-0.6, m=0.02, sigma=0.15)
    T = 0.5
    k = np.linspace(-0.5, 0.3, 60)
    iv = true.implied_vol(k, T)
    p = fit_svi(k, iv, np.full_like(k, 100.0), T, loss="linear")
    assert np.max(np.abs(p.implied_vol(k, T) - iv)) < 1e-4


def test_butterfly_diagnostic():
    ok = SVIRaw(a=0.01, b=0.1, rho=-0.6, m=0.0, sigma=0.2)
    k = np.linspace(-1.5, 1.5, 601)
    assert ok.is_valid() and ok.satisfies_lee_bounds() and ok.min_g(k) >= 0
    # a very steep, sharply curved smile with tiny variance has a negative density
    bad = SVIRaw(a=-0.05, b=1.5, rho=-0.9, m=0.0, sigma=0.04)
    assert bad.min_g(k) < 0


def test_svi_model_still_available(synthetic):
    cfg = Config()
    cfg.fit.model = "svi"
    res = fit_smiles(synthetic[1], cfg)
    s = res.summary()
    assert res.model == "svi" and len(s) >= 12
    assert s["rmse_iv_bp"].max() < 25
    assert s["pct_within_ba"].mean() > 85
