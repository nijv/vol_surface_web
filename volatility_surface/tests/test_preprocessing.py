import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from volsurf import Config
from volsurf.black import black_price
from volsurf.data import CboeProvider, OptionChain, SchemaError, parse_occ_symbol
from volsurf.preprocessing import CleaningReport, basic_filters, build_market_data
from volsurf.preprocessing.quotes import otm_equivalent

FIXTURE = Path(__file__).parent / "fixtures" / "cboe_sample.json"


def test_occ_parser():
    m = parse_occ_symbol("SPXW251017C05800000")
    assert m == {"root": "SPXW", "expiry": pd.Timestamp("2025-10-17"), "option_type": "C", "strike": 5800.0}
    assert parse_occ_symbol("SPY 251017P00580500")["strike"] == 580.5
    assert parse_occ_symbol("garbage") is None


def test_cboe_parser_on_fixture():
    ch = CboeProvider().parse(json.loads(FIXTURE.read_text()), "SPX")
    assert ch.spot == 5000.0 and ch.source == "cboe"
    q = ch.quotes
    assert set(q["root"]) == {"SPX", "SPXW"}
    assert (q.loc[q["root"] == "SPX", "settlement"] == "AM").all()
    assert (q.loc[q["root"] == "SPXW", "settlement"] == "PM").all()


def test_schema_validation():
    with pytest.raises(SchemaError):
        OptionChain("X", 100.0, "2026-01-02 10:00", pd.DataFrame({"strike": [1.0]}))
    with pytest.raises(SchemaError):
        OptionChain("X", -1.0, "2026-01-02 10:00",
                    pd.DataFrame({"expiry": ["2026-02-01"], "strike": [1], "option_type": ["C"], "bid": [1], "ask": [2]}))


def test_forwards_recovered(synthetic):
    prov, chain = synthetic
    md = build_market_data(chain)
    truth = prov.truth.assign(e=prov.truth["expiry"].dt.tz_localize(None))
    for e, f in md.forwards.items():
        t = truth[truth["e"] == e.tz_localize(None).normalize()].iloc[0]
        assert abs(f.forward / t["forward"] - 1) < 5e-4
        assert abs(f.df - t["df"]) < 1e-2


def test_crossed_quotes_removed(synthetic):
    _, chain = synthetic
    report = CleaningReport()
    q = basic_filters(chain, Config().cleaning, report)
    assert (q["defect"] == "").all()
    assert report.dropped["crossed_quote"] >= 1


def test_cboe_timestamp_is_utc():
    payload = json.loads(FIXTURE.read_text())
    ch = CboeProvider().parse(payload, "SPX")
    # "2025-10-01 16:15:00" in the payload is UTC, i.e. 12:15 in New York (EDT)
    assert ch.valuation_time == pd.Timestamp("2025-10-01 12:15", tz="America/New_York")


def _illiquid_slice(F=100.0, DF=0.99, T=0.25, sigma=0.3):
    """Calls bid only in the money, puts bid only in the money (OTM side has no bid)."""
    K = np.array([80.0, 90.0, 100.0, 110.0, 120.0])
    rows = []
    for is_call, cp in ((True, "C"), (False, "P")):
        px = black_price(F, K, T, sigma, is_call, DF)
        itm = (K < F) if is_call else (K > F)
        for k_, p_, i_ in zip(K, px, itm):
            rows.append({"strike": k_, "option_type": cp, "bid": round(p_ - 0.05, 2) if i_ else 0.0,
                         "ask": round(p_ + 0.05, 2), "open_interest": 10, "volume": 0})
    return pd.DataFrame(rows), F, DF, T, sigma


def test_itm_quotes_recovered_by_parity():
    g, F, DF, T, sigma = _illiquid_slice()
    s = otm_equivalent(g, F, DF).set_index("strike")
    # every strike becomes an OTM-equivalent quote; the bids away from the money come from parity
    assert ((s["option_type"] == "P") == (s.index < F)).all()
    assert (s.loc[[80.0, 90.0, 110.0, 120.0], "bid_src"] == "parity").all()
    true_otm = black_price(F, s.index.to_numpy(), T, sigma, (s["option_type"] == "C").to_numpy(), DF)
    assert (s["bid"].to_numpy() <= true_otm + 1e-9).all() and (true_otm <= s["ask"].to_numpy() + 1e-9).all()
    # without parity the same strikes have no bid at all
    assert (otm_equivalent(g, F, DF, use_parity=False)["bid"] == 0).all()


def test_zero_bid_quotes_become_ask_bounds(synthetic):
    md = build_market_data(synthetic[1])
    assert len(md.bounds) > 0 and md.report.n_bounds == len(md.bounds)
    assert (md.bounds["bid"] <= 0).all() and md.bounds["iv_ask"].notna().all()
    assert (md.quotes["bid"] > 0).all()


def test_quality_grades(synthetic):
    qd = build_market_data(synthetic[1]).quality()
    assert set(qd["grade"]) <= {"high", "medium", "low"} and len(qd) >= 12


def test_only_otm_quotes_kept(synthetic):
    md = build_market_data(synthetic[1])
    q = md.quotes
    assert ((q["option_type"] == "P") == (q["strike"] < q["forward"])).all()


def test_min_days_filter(synthetic):
    cfg = Config()
    cfg.cleaning.min_days = 10
    md = build_market_data(synthetic[1], cfg)
    assert md.quotes["T"].min() * 365 >= 10


def test_adjusted_contracts_dropped():
    base = {"expiry": ["2026-02-20"] * 3, "strike": [100.0] * 3, "option_type": ["C"] * 3,
            "bid": [1.0, 5.0, 2.0], "ask": [1.2, 5.5, 2.2]}
    ch = OptionChain("AAPL", 100.0, "2026-01-02 10:00",
                     pd.DataFrame({**base, "root": ["AAPL", "AAPL1", "AAPL"], "adjusted": [False, False, True]}))
    report = CleaningReport()
    q = basic_filters(ch, Config().cleaning, report)
    assert list(q["root"]) == ["AAPL"] and q["bid"].iloc[0] == 1.0
    assert report.dropped["adjusted_contract"] == 2


def test_ticker_validation():
    from volsurf.data.cboe import validate_ticker
    assert validate_ticker("^spx") == "SPX" and validate_ticker("brk.b") == "BRK.B"
    for bad in ["../etc/passwd", "SPY?x=1", "SPY/../X", "", "A" * 13, "SP Y"]:
        with pytest.raises(ValueError):
            validate_ticker(bad)
    with pytest.raises(ValueError):
        CboeProvider().url("SPY/../../x")


def test_malformed_cboe_payload_is_a_clean_error():
    for payload in [{}, {"data": None}, {"data": {"current_price": "x", "options": []}}]:
        with pytest.raises(ValueError):
            CboeProvider().parse(payload, "SPY")


def test_config_validation():
    from volsurf import ConfigError
    for bad in [{"fit": {"loss": "softl1"}}, {"fit": {"model": "sabr"}}, {"fit": {"min_iv_spread": 0.0}},
                {"cleaning": {"min_quotes_per_expiry": 2}}, {"cleaning": {"use_itm_via_parity": 1}},
                {"cleaning": {"max_years": "3"}}, {"fitting": {}}, {"fit": {"lossy": 1}}]:
        with pytest.raises(ConfigError):
            Config.from_dict(bad)
    assert Config.from_dict({"cleaning": {"max_years": 2}}).cleaning.max_years == 2.0


def test_early_close_and_provider_expiry_time():
    from volsurf.preprocessing.clock import expiry_datetime
    cfg = Config().cleaning
    t = expiry_datetime("2026-11-27", "PM", early_close_dates=cfg.early_close_dates)
    assert (t.hour, t.minute) == (13, 0)
    assert expiry_datetime("2026-11-27", "AM", early_close_dates=cfg.early_close_dates).hour == 9
    assert expiry_datetime("2026-11-30", "PM", early_close_dates=cfg.early_close_dates).hour == 16
    q = pd.DataFrame({"expiry": ["2026-11-27"] * 2, "strike": [100.0, 100.0], "option_type": ["C", "P"],
                      "bid": [1.0, 1.0], "ask": [1.1, 1.1],
                      "expiry_time": [pd.Timestamp("2026-11-27 12:15", tz="America/New_York"), pd.NaT]})
    out = basic_filters(OptionChain("X", 100.0, "2026-11-27 10:15", q), cfg, CleaningReport())
    assert np.allclose(out["T"] * 365 * 24, [2.0, 2.75])   # given 12:15 vs rule-based 13:00


def test_zero_dte_expiry_is_fitted():
    from volsurf import fit_smiles
    from volsurf.data import SyntheticProvider
    prov = SyntheticProvider(valuation_time="2026-09-25 10:00", days=(0, 1, 3, 7, 14, 30, 63))
    res = fit_smiles(prov.fetch("SYN"))
    assert res.fits[0].T * 365 * 24 == pytest.approx(6.0) and res.arbitrage_free
    truth = prov.true_implied_vol()
    t0 = truth[truth["T"] == truth["T"].min()]
    k = np.log(t0["strike"] / t0["forward"]).to_numpy()
    near = np.abs(k) < 0.5 * res.fits[0].atm_vol * np.sqrt(res.fits[0].T)
    err = np.abs(res.fits[0].implied_vol(k[near]) - t0["iv"].to_numpy()[near])
    assert np.median(err) < 0.01   # 1 vol point on a 6-hour Heston smile
