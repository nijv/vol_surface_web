import numpy as np
import pandas as pd
import pytest

from volsurf import Config, fit_smiles
from volsurf.black import black_price, implied_vol
from volsurf.data import OptionChain, SchemaError
from volsurf.preprocessing import build_market_data
from volsurf.preprocessing.american import eep, european_equivalent


def crr(S, K, T, r, q, sig, call, divs=(), n=4000, american=True):
    """Independent reference: plain CRR tree, escrowed dividends (shares no code with volsurf)."""
    dt = T / n
    u = np.exp(sig * np.sqrt(dt))
    d = 1 / u
    p = (np.exp((r - q) * dt) - d) / (u - d)
    disc = np.exp(-r * dt)

    def pv(t):
        return sum(a * np.exp(-r * (ti - t)) for ti, a in divs if t < ti <= T)

    s0 = S - pv(0)
    j = np.arange(n + 1)
    v = np.maximum((s0 * u**j * d ** (n - j) - K) * (1 if call else -1), 0)
    for i in range(n - 1, -1, -1):
        v = disc * (p * v[1:i + 2] + (1 - p) * v[:i + 1])
        if american:
            jj = np.arange(i + 1)
            v = np.maximum(v, (s0 * u**jj * d ** (i - jj) + pv(i * dt) - K) * (1 if call else -1))
    return v[0]


@pytest.mark.parametrize("K,call,divs", [(90, False, ()), (110, False, ()), (100, True, ((0.5, 3.0),)),
                                         (95, False, ((0.25, 1.0), (0.75, 1.0)))])
def test_american_price_matches_reference_tree(K, call, divs):
    S, r, T, sig = 100.0, 0.05, 1.0, 0.3
    s_star = S - sum(a * np.exp(-r * t) for t, a in divs)
    F, DF = s_star * np.exp(r * T), np.exp(-r * T)
    dt_, da = np.array([t for t, _ in divs]), np.array([a for _, a in divs])
    ours = float(black_price(F, K, T, sig, call, DF)) + eep(s_star, np.array([K]), T, r, 0.0, np.array([sig]),
                                                          np.array([call]), dt_, da)[0]
    assert abs(ours - crr(S, K, T, r, 0.0, sig, call, divs)) < 3e-3   # < 0.01 vol points here


def test_call_without_dividends_has_no_premium():
    e = eep(100.0, np.array([80.0, 100.0, 120.0]), 1.0, 0.05, 0.0, np.full(3, 0.3), np.ones(3, bool),
            np.array([]), np.array([]))
    assert np.all(e == 0.0)


def test_round_trip_recovers_european_price():
    S, r, T, sig = 100.0, 0.04, 0.5, 0.35
    F, DF = S * np.exp(r * T), np.exp(-r * T)
    K = np.array([80.0, 95.0, 100.0, 105.0, 120.0])
    put = np.array([True, True, False, False, False]) == False  # noqa: E712  (calls above 100)
    is_call = ~np.array([True, True, True, False, False])
    amer = np.array([crr(S, k, T, r, 0.0, sig, c) for k, c in zip(K, is_call)])
    euro = european_equivalent(amer, K, is_call, S, F, DF, T)
    assert np.allclose(euro, black_price(F, K, T, sig, is_call, DF), atol=2e-3)
    assert put.dtype == bool


def test_quote_below_exercise_value_is_not_converted():
    out = european_equivalent(np.array([19.0]), np.array([120.0]), np.array([False]), 100.0, 102.0, 0.98, 1.0)
    assert np.isnan(out[0])


def _american_chain(divs):
    """An American chain priced on a known smile by an independent tree."""
    S, r, T, val = 100.0, 0.045, 0.4, pd.Timestamp("2026-03-02 15:00", tz="America/New_York")
    expiry = (val + pd.Timedelta(days=round(T * 365))).normalize()
    T = ((expiry + pd.Timedelta(hours=16)) - val).total_seconds() / (365 * 86400)
    rows, truth = [], {}
    for K in np.arange(75.0, 126.0, 2.5):
        sig = 0.30 - 0.25 * np.log(K / S) + 0.4 * np.log(K / S) ** 2       # skewed smile
        truth[K] = sig
        for cp in ("C", "P"):
            px = crr(S, K, T, r, 0.0, sig, cp == "C", divs, n=2000)
            rows.append({"expiry": expiry, "strike": K, "option_type": cp, "bid": round(px * 0.995 - 0.005, 4),
                         "ask": round(px * 1.005 + 0.005, 4), "exercise": "american", "root": "XYZ"})
    dv = pd.DataFrame({"ex_date": [val + pd.Timedelta(days=round(t * 365)) for t, _ in divs],
                       "amount": [a for _, a in divs]}) if divs else None
    rates = pd.DataFrame({"T": [0.1, 1.0], "rate": [r, r]})
    return OptionChain("XYZ", S, val, pd.DataFrame(rows), dividends=dv, rates=rates), truth


@pytest.mark.parametrize("divs", [(), ((0.2, 1.5),)])
def test_pipeline_recovers_smile_of_american_chain(divs):
    chain, truth = _american_chain(divs)
    md = build_market_data(chain, Config())
    q = md.quotes
    err = np.abs(q["iv_mid"].to_numpy() - np.array([truth[k] for k in q["strike"]]))
    # mid of a symmetric +-0.5% band around the true price: the conversion is the only error source
    assert np.median(err) < 5e-4 and np.max(err) < 3e-3
    # without the conversion the ITM-converted puts carry the early-exercise premium
    raw = build_market_data(chain, Config.from_dict({"american": {"deamericanize": False}})).quotes
    err_raw = np.abs(raw["iv_mid"].to_numpy() - np.array([truth[k] for k in raw["strike"]]))
    assert np.max(err_raw) > 2 * np.max(err)
    assert fit_smiles(chain).arbitrage_free


def test_dividend_and_rate_schema_validation():
    q = pd.DataFrame({"expiry": ["2026-06-19"], "strike": [100.0], "option_type": ["C"], "bid": [1.0], "ask": [1.2]})
    for bad in [pd.DataFrame({"ex_date": ["2026-04-01"]}), pd.DataFrame({"ex_date": ["x"], "amount": [1.0]}),
                pd.DataFrame({"ex_date": ["2026-04-01"], "amount": [-1.0]})]:
        with pytest.raises(SchemaError):
            OptionChain("X", 100.0, "2026-03-02 10:00", q, dividends=bad)
    for bad in [pd.DataFrame({"T": [0.0], "rate": [0.04]}), pd.DataFrame({"T": [1.0], "rate": [4.3]}),
                pd.DataFrame({"T": [1.0]})]:
        with pytest.raises(SchemaError):
            OptionChain("X", 100.0, "2026-03-02 10:00", q, rates=bad)
    ch = OptionChain("X", 100.0, "2026-03-02 10:00", q, rates=pd.DataFrame({"T": [1.0, 0.5], "rate": [0.05, 0.04]}))
    assert abs(ch.discount_factor(0.75) - np.exp(-0.045 * 0.75)) < 1e-15
    assert implied_vol is not None


def test_deep_itm_quotes_are_converted_exactly_or_rejected():
    # The plain fixed point stalls deep in the money (it used to drop such quotes silently after
    # its iteration cap), and an American put on its exercise boundary has a price that is flat in
    # vol: the conversion must then reject the quote, never return an arbitrary price.
    S, r, T, sig = 100.0, 0.05, 0.5, 0.3
    F, DF = S * np.exp(r * T), np.exp(-r * T)
    K = np.linspace(70.0, 140.0, 29)
    is_call = K < 100.0                                    # all in the money
    amer = np.array([crr(S, k, T, r, 0.0, sig, c, n=3000) for k, c in zip(K, is_call)])
    euro = european_equivalent(amer, K, is_call, S, F, DF, T)
    ok = np.isfinite(euro)
    assert ok.sum() >= 20
    assert np.max(np.abs(euro[ok] - black_price(F, K[ok], T, sig, is_call[ok], DF))) < 3e-3
    assert np.all(K[~ok] > 115.0)                          # only deep ITM puts are rejected


def test_compiled_tree_matches_numpy_reference():
    from volsurf.preprocessing.american import _eep_tree_numpy, eep_tree
    rng = np.random.default_rng(5)
    K = rng.uniform(60, 160, 300)
    sig = rng.uniform(0.05, 1.2, 300)
    is_call = rng.random(300) < 0.5
    for divs in [(np.array([]), np.array([])), (np.array([0.1, 0.35]), np.array([1.2, 0.8]))]:
        for n in (101, 203):
            a = eep_tree(98.0, K, 0.5, 0.043, 0.01, sig, is_call, *divs, n)
            b = _eep_tree_numpy(98.0, K, 0.5, 0.043, 0.01, sig, is_call, *divs, n)
            assert np.allclose(a, b, rtol=1e-11, atol=1e-12)
