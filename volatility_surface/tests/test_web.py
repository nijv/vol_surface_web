import json
from dataclasses import replace

import jsonschema
import numpy as np
import pytest

from volsurf import publish
from volsurf.metrics import surface_metrics
from volsurf.web import DELTA_COLUMNS, render_html, schema, surface_mesh, web_payload


@pytest.fixture(scope="module")
def payload(result):
    chk = publish.check(result)
    _, status = publish.select(result, chk, None)
    return web_payload(result, check=chk, status=status, include_quotes=True)


def test_payload_matches_schema_and_is_strict_json(payload):
    jsonschema.validate(payload, schema())
    back = json.loads(json.dumps(payload, allow_nan=False))      # no NaN / inf anywhere
    assert back == payload


def test_schema_rejects_a_broken_payload(payload):
    bad = json.loads(json.dumps(payload))
    bad["expiries"][0]["atm_vol"] = -1.0
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate(bad, schema())


def test_surface_rows_are_rectangular_and_follow_the_model(result, payload):
    rows = payload["surface"]["rows"]
    assert len({len(r["iv"]) for r in rows}) == 1
    assert [r["days"] for r in rows] == sorted(r["days"] for r in rows)
    by_exp = {f.expiry_dt.date().isoformat(): f for f in result.fits}
    fitted = [r for r in rows if r["expiry"] is not None]
    assert fitted
    for r in fitted:                                              # fitted rows are the smile itself
        f = by_exp[r["expiry"]]
        k = np.log(np.array(r["strikes"]) / f.forward)
        assert np.allclose(r["iv"], 100 * f.implied_vol(k), atol=0.006)   # vols rounded to 0.01


def test_interpolated_rows_keep_total_variance_ordered(result):
    m = surface_mesh(result, extrapolate=0.0)
    k = np.log(m["strike"] / m["forward"][:, None])
    w = (m["iv"] / 100.0) ** 2 * m["T"][:, None]
    for i in range(len(m["T"]) - 1):                              # same k on both rows -> w non-decreasing
        kk = np.linspace(max(k[i].min(), k[i + 1].min()), min(k[i].max(), k[i + 1].max()), 50)
        assert np.all(np.interp(kk, k[i + 1], w[i + 1]) >= np.interp(kk, k[i], w[i]) - 1e-6)


def test_metrics_and_delta_grid_agree(result, payload):
    m = surface_metrics(result)
    assert payload["metrics"]["atm_vol"]["30d"] == pytest.approx(100 * m["constant_maturity"]["atm_vol_30d"])
    cols = payload["delta_grid"]["columns"]
    assert cols == [c[0] for c in DELTA_COLUMNS]
    i25p, i25c = cols.index("25P"), cols.index("25C")
    for row, e in zip(payload["delta_grid"]["rows"], payload["expiries"]):
        assert row["iv"][i25p] == pytest.approx(e["vol_p25"], abs=0.006)
        assert row["iv"][i25c] == pytest.approx(e["vol_c25"], abs=0.006)
        strikes = [s for s in row["strikes"] if s is not None]
        assert strikes == sorted(strikes)                         # put wing -> call wing


def test_quotes_are_opt_in(result, payload):
    assert all("quotes" in s for s in payload["smiles"])
    assert not any("quotes" in s for s in web_payload(result)["smiles"])


def test_publish_state_is_carried(result):
    f = result.fits[0]
    blocked = replace(result, fits=[replace(f, min_g=-1.0), *result.fits[1:]])
    chk = publish.check(blocked)
    _, status = publish.select(blocked, chk, result)
    p = web_payload(result, check=chk, status=status)
    assert p["publish"]["status"] == "kept_last_good" and p["publish"]["publishable"] is False
    assert any("arbitrage" in r for r in p["publish"]["reasons"])


def test_html_embeds_data_safely(payload):
    hostile = json.loads(json.dumps(payload))
    hostile["source"] = "</script><script>alert(1)</script><!--"
    html = render_html([hostile])
    assert html.count("</script>") == 2                           # the two real script tags only
    assert "<!--" not in html.split("<script>", 1)[1]
    assert html.startswith("<!doctype html>") and "<title>" in html
    frag = render_html(hostile, standalone=False)
    assert not frag.lstrip().lower().startswith("<!doctype") and "<body" not in frag
    data = html.split("var DATA = ", 1)[1].split(";\n", 1)[0]
    assert json.loads(data)[0]["source"] == hostile["source"]     # escapes decode back to the original


def test_render_needs_a_surface():
    with pytest.raises(ValueError):
        render_html([])
