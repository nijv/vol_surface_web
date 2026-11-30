import json
from dataclasses import replace

import numpy as np
import pandas as pd

from volsurf import Config, SmileResult, fit_smiles, publish
from volsurf.data import OptionChain


def test_result_round_trips_through_json(result):
    d = json.loads(json.dumps(result.to_dict(), allow_nan=False))      # strict JSON: no NaN
    back = SmileResult.from_dict(d)
    assert back.underlying == result.underlying and back.method == result.method
    assert back.arbitrage_free == result.arbitrage_free and len(back.fits) == len(result.fits)
    k = np.linspace(-0.3, 0.3, 61)
    for a, b in zip(result.fits, back.fits):
        assert np.allclose(a.implied_vol(k), b.implied_vol(k), rtol=0, atol=1e-15)
        assert a.expiry_dt == b.expiry_dt and a.slice_model == b.slice_model


def test_stickiness_survives_a_restart(synthetic):
    _, chain = synthetic
    first = fit_smiles(chain)
    stored = json.loads(json.dumps(first.to_dict(), allow_nan=False))
    again = fit_smiles(chain, previous=stored)
    assert again.method == first.method


def test_previous_for_another_name_is_rejected(synthetic, result):
    _, chain = synthetic
    d = result.to_dict()
    d["underlying"] = "OTHER"
    try:
        fit_smiles(chain, previous=d)
    except ValueError as e:
        assert "OTHER" in str(e)
    else:
        raise AssertionError("expected ValueError")


def test_stale_quotes_dropped(synthetic):
    _, chain = synthetic
    q = chain.quotes.copy()
    q["quote_time"] = chain.valuation_time - pd.Timedelta(seconds=30)
    q.loc[q.index[::10], "quote_time"] = chain.valuation_time - pd.Timedelta(hours=2)
    ch = OptionChain(chain.underlying, chain.spot, chain.valuation_time, q)
    res = fit_smiles(ch, Config.from_dict({"fit": {"refine": "none"}}))
    assert res.market.report.dropped["stale_quote"] == len(q.index[::10])
    assert publish.check(res).ok


def test_lagging_spot_blocks_and_last_good_is_kept(synthetic, result):
    _, chain = synthetic
    ch = OptionChain(chain.underlying, chain.spot, chain.valuation_time, chain.quotes,
                     spot_time=chain.valuation_time - pd.Timedelta(minutes=10))
    res = fit_smiles(ch, Config.from_dict({"fit": {"refine": "none"}}))
    chk = publish.check(res)
    assert not chk.ok and "spot" in chk.reasons[0]
    shown, status = publish.select(res, chk, result)
    assert shown is result and status == "kept_last_good"
    later = res.valuation_time + pd.Timedelta(hours=2)
    assert publish.select(res, chk, result, now=later) == (None, "none")
    assert publish.select(result, publish.check(result), None)[1] == "new"


def test_only_a_shown_fallback_blocks(result):
    """A high-grade expiry on the fallback slice blocks; one whose eSSVI fallback was then refined
    to its own quotes (the published slice is SVI) does not."""
    from volsurf.arbitrage import as_raw
    i = next(i for i, f in enumerate(result.fits) if f.grade == "high")
    f = result.fits[i]
    bb = f.backbone if f.backbone is not None else f.params
    shown = replace(result, fits=[*result.fits[:i], replace(f, params=bb, note="fallback"), *result.fits[i + 1:]])
    chk = publish.check(shown)
    assert not chk.ok and any("fell back" in r for r in chk.reasons)
    refined = replace(f, params=as_raw(bb), backbone=bb, note="fallback; svi refined")
    ok = replace(result, fits=[*result.fits[:i], refined, *result.fits[i + 1:]])
    assert publish.check(ok).ok
