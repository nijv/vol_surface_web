import numpy as np

from volsurf.black import black_price, black_vega, implied_total_std, implied_vol


def test_put_call_parity():
    F, K, T, s, df = 100.0, np.array([80.0, 100.0, 120.0]), 0.5, 0.25, 0.98
    c = black_price(F, K, T, s, True, df)
    p = black_price(F, K, T, s, False, df)
    assert np.allclose(c - p, df * (F - K))


def test_implied_vol_roundtrip():
    F, T, df = 100.0, 0.25, 0.99
    K = np.linspace(60, 160, 41)
    sig = 0.15 + 0.3 * (np.log(K / F)) ** 2
    for is_call in (True, False):
        px = black_price(F, K, T, sig, is_call, df)
        assert np.allclose(implied_vol(px, F, K, T, is_call, df), sig, atol=1e-8)


def test_arbitrage_prices_give_nan():
    # below intrinsic and above the forward: no volatility reproduces them
    s = implied_total_std(np.array([-0.1, 0.0]), np.array([0.05, 1.2]), True)
    assert np.isnan(s).all()


def test_vega_matches_finite_difference():
    F, K, T, s = 100.0, 105.0, 0.5, 0.2
    h = 1e-5
    fd = (black_price(F, K, T, s + h, True) - black_price(F, K, T, s - h, True)) / (2 * h)
    assert np.isclose(black_vega(F, K, T, s), fd, rtol=1e-6)
