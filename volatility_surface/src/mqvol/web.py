"""Web payload: what the MenthorQ front end draws, as plain JSON, and a reference HTML page.

``web_payload(res)`` turns a fitted surface into display-ready data, so the front end needs no
model code (schema: ``mqvol/schemas/surface_web.schema.json``):

* ``surface``: the 3D mesh over the typical quoted moneyness range, one row per maturity (fitted
  expiries plus interpolated rows), each with its strikes, implied vols (%) and a ``quoted`` mask;
* ``smiles``: per expiry, the fitted smile over its quoted strikes widened on each side, with the
  same mask, and optionally the market bid / ask / mid IVs (``include_quotes``; check the data
  licence before showing quotes to subscribers);
* ``delta_grid``: implied vol by forward delta (10-delta put ... 10-delta call) per expiry;
* ``term_structure`` and ``metrics`` (``metrics.surface_metrics``: ATM IV at constant maturities,
  25-delta risk reversal and butterfly, expected moves, IV rank when a history is kept).

Every number is finite or null (``json.dumps(..., allow_nan=False)`` succeeds); vols are in percent
rounded to 0.01 (one basis point), times are ISO 8601. ``render_html`` embeds payloads in a
self-contained page (Plotly from a pinned CDN build) that shows how the data is meant to be drawn.
"""
from __future__ import annotations

import json
from importlib import resources
from pathlib import Path

import numpy as np
import pandas as pd

from .metrics import strike_at_delta, surface_metrics
from .pipeline import SmileResult

WEB_SCHEMA_VERSION = 1
# forward deltas of the delta grid: puts (-0.10 ... -0.45), the 50-delta call, calls (0.45 ... 0.10)
DELTA_COLUMNS = tuple([(f"{d}P", d / 100, False) for d in (10, 15, 20, 25, 30, 35, 40, 45)]
                      + [("50C", 0.50, True)]
                      + [(f"{d}C", d / 100, True) for d in (45, 40, 35, 30, 25, 20, 15, 10)])
PLOTLY_URL = "https://cdn.jsdelivr.net/npm/plotly.js-dist-min@2.35.2/plotly.min.js"


def surface_mesh(res: SmileResult, max_days: float = 180.0, n_strikes: int = 160, extrapolate: float = 0.25,
                 n_maturities: int = 90) -> dict:
    """Display mesh of the surface: implied vol (%) over strike and maturity.

    The mesh follows standardised moneyness z = k / (sigma_atm sqrt(T)), placed at strike
    K = F e^{z sigma_atm sqrt(T)}: every maturity gets the same resolution and the edges are smooth.
    The z range is the median quoted range over the expiries, widened by ``extrapolate`` (far
    extrapolation of a short expiry is meaningless), and each row is clipped to the strikes quoted
    on any drawn expiry. Between fitted expiries total variance is interpolated linearly in T at
    fixed log-moneyness (w stays non-decreasing in T: no calendar arbitrage), the forward
    log-linearly, the ATM std and quoted range linearly. ``quoted`` is False outside the
    (interpolated) quoted range of the row. Display only.
    """
    fits = [f for f in res.fits if f.T * 365.0 <= max_days] or res.fits[:1]
    Ts = np.array([f.T for f in fits])
    sd = np.array([f.atm_vol * np.sqrt(f.T) for f in fits])
    z_lo = float(np.median(np.array([f.k_min for f in fits]) / sd))
    z_hi = float(np.median(np.array([f.k_max for f in fits]) / sd))
    u = np.linspace(0.0, 1.0, n_strikes)
    kq_lo = min(f.forward * np.exp(f.k_min) for f in fits)
    kq_hi = max(f.forward * np.exp(f.k_max) for f in fits)
    Tg = np.unique(np.concatenate([Ts, np.linspace(Ts.min(), Ts.max(), n_maturities)]))
    KK, IV, qg, FF = [], [], [], []
    for T in Tg:
        j = int(np.clip(np.searchsorted(Ts, T) - 1, 0, max(len(Ts) - 2, 0)))
        a, b = fits[j], fits[min(j + 1, len(fits) - 1)]
        x = 0.0 if b is a else (T - a.T) / (b.T - a.T)
        F = np.exp((1 - x) * np.log(a.forward) + x * np.log(b.forward))
        sdT = (1 - x) * sd[j] + x * sd[min(j + 1, len(fits) - 1)]
        k_a = max(z_lo * (1 + extrapolate) * sdT, np.log(kq_lo / F))     # each side widened by its own extent
        k_b = min(z_hi * (1 + extrapolate) * sdT, np.log(kq_hi / F))
        q_lo, q_hi = (1 - x) * a.k_min + x * b.k_min, (1 - x) * a.k_max + x * b.k_max
        k = k_a + u * (k_b - k_a)
        w = (1 - x) * a.params.w(k) + x * b.params.w(k)
        KK.append(F * np.exp(k))
        FF.append(F)
        IV.append(100.0 * np.sqrt(np.maximum(w, 0.0) / T))
        qg.append((k >= q_lo - 1e-12) & (k <= q_hi + 1e-12))
    return {"fits": fits, "T": Tg, "fitted": np.isin(Tg, Ts), "forward": np.array(FF),
            "strike": np.array(KK), "iv": np.array(IV), "quoted": np.array(qg)}


def _json_safe(x, digits: int | None = None):
    """Plain Python types only; NaN and infinities become None, timestamps ISO 8601."""
    if isinstance(x, dict):
        return {str(k): _json_safe(v, digits) for k, v in x.items()}
    if isinstance(x, (list, tuple, np.ndarray)):
        return [_json_safe(v, digits) for v in x]
    if isinstance(x, (bool, np.bool_)):
        return bool(x)
    if isinstance(x, (int, np.integer)):
        return int(x)
    if isinstance(x, (float, np.floating)):
        x = float(x)
        if not np.isfinite(x):
            return None
        return round(x, digits) if digits is not None else x
    if isinstance(x, pd.Timestamp):
        return x.isoformat()
    return x


def _r(a, digits):
    """Round an array for the payload (vols in % to 0.01, strikes to 1e-4)."""
    return _json_safe(np.asarray(a, dtype=float), digits)


def _smile(f, n: int, extrapolate: float, market) -> dict:
    span = f.k_max - f.k_min
    k = np.linspace(f.k_min - extrapolate * span, f.k_max + extrapolate * span, n)
    out = {"expiry": f.expiry_dt.date().isoformat(), "days": round(f.T * 365.0, 3), "forward": f.forward,
           "strikes": _r(f.forward * np.exp(k), 4), "iv": _r(100.0 * f.implied_vol(k), 2),
           "quoted": [bool(v) for v in (k >= f.k_min) & (k <= f.k_max)]}
    if market is not None:
        g = dict(market.slices()).get(f.expiry_dt)
        if g is not None and len(g):
            g = g.sort_values("k")
            out["quotes"] = {"strikes": _r(f.forward * np.exp(g["k"].to_numpy()), 4),
                             "iv_bid": _r(100.0 * g["iv_bid"].to_numpy(), 2),
                             "iv_ask": _r(100.0 * g["iv_ask"].to_numpy(), 2),
                             "iv_mid": _r(100.0 * g["iv_mid"].to_numpy(), 2)}
    return out


def _delta_row(f) -> dict:
    ks = np.array([strike_at_delta(f, d, call) for _, d, call in DELTA_COLUMNS])
    iv = np.array([100.0 * float(f.implied_vol(k)) if np.isfinite(k) else np.nan for k in ks])
    return {"expiry": f.expiry_dt.date().isoformat(), "days": round(f.T * 365.0, 3),
            "iv": _r(iv, 2), "strikes": _r(f.forward * np.exp(ks), 4),
            "quoted": [bool(np.isfinite(k) and f.k_min <= k <= f.k_max) for k in ks]}


def web_payload(res: SmileResult, metrics: dict | None = None, check=None, status: str | None = None,
                max_days: float = 365.0, n_strikes: int = 61, n_maturities: int = 60, smile_points: int = 61,
                extrapolate: float = 0.25, include_quotes: bool = False) -> dict:
    """Display-ready JSON of a surface for the web front end (see the module docstring).

    ``metrics`` defaults to ``surface_metrics(res)`` (pass the runner's, which carries IV rank);
    ``check`` (a ``publish.PublishCheck``) and ``status`` (``publish.select``) add the publish state.
    """
    if not res.fits:
        raise ValueError("surface has no fitted expiries")
    metrics = surface_metrics(res) if metrics is None else metrics
    # common standardised-moneyness range (the median quoted range, not widened): rows vary smoothly
    # with maturity, so a web 3D chart, which cannot fade part of a surface, needs no masking
    m = surface_mesh(res, max_days=max_days, n_strikes=n_strikes, extrapolate=0.0, n_maturities=n_maturities)
    by_exp = {r["expiry"]: r for r in metrics["expiries"]}
    mesh_fits = {round(f.T, 12): f for f in m["fits"]}
    rows = []
    for i, T in enumerate(m["T"]):
        f = mesh_fits.get(round(float(T), 12)) if m["fitted"][i] else None
        rows.append({"days": round(float(T) * 365.0, 3), "expiry": f.expiry_dt.date().isoformat() if f else None,
                     "forward": float(m["forward"][i]), "strikes": _r(m["strike"][i], 4),
                     "iv": _r(m["iv"][i], 2), "quoted": [bool(v) for v in m["quoted"][i]]})
    market = res.market if include_quotes else None
    expiries = []
    for f in res.fits:
        e = by_exp.get(f.expiry_dt.date().isoformat(), {})
        expiries.append({
            "expiry": f.expiry_dt.date().isoformat(), "expiry_time": f.expiry_dt.isoformat(),
            "days": f.T * 365.0, "forward": f.forward, "atm_vol": 100.0 * f.atm_vol,
            "vol_p25": 100.0 * e.get("vol_p25", np.nan), "vol_c25": 100.0 * e.get("vol_c25", np.nan),
            "vol_p10": 100.0 * e.get("vol_p10", np.nan), "vol_c10": 100.0 * e.get("vol_c10", np.nan),
            "rr25": 100.0 * e.get("rr25", np.nan), "bf25": 100.0 * e.get("bf25", np.nan),
            "expected_move": e.get("expected_move_1sd", np.nan),
            "expected_move_pct": e.get("expected_move_1sd_pct", np.nan), "straddle": e.get("straddle", np.nan),
            "strike_quoted_min": f.forward * np.exp(f.k_min), "strike_quoted_max": f.forward * np.exp(f.k_max),
            "grade": f.grade, "slice_model": f.slice_model, "n_quotes": f.n_quotes,
            "pct_within_ba": f.pct_within_ba, "rmse_iv_bp": f.rmse_iv_bp,
        })
    cm = metrics["constant_maturity"]
    out = {
        "schema_version": WEB_SCHEMA_VERSION, "underlying": res.underlying, "source": res.source,
        "valuation_time": res.valuation_time.isoformat() if res.valuation_time is not None else None,
        "spot": res.spot, "model": res.model, "method": res.method, "arbitrage_free": bool(res.arbitrage_free),
        "publish": {"status": status, "publishable": None if check is None else bool(check.ok),
                    "reasons": [] if check is None else list(check.reasons),
                    "warnings": [] if check is None else list(check.warnings)},
        "conventions": {"vol": "Black-76 implied vol in percent, calendar time (act/365)",
                        "delta": "undiscounted forward delta; put deltas shown by absolute value",
                        "moneyness": "strike / forward of the same expiry",
                        "quoted": "false where the smile is extrapolated beyond the quoted strikes"},
        "metrics": {
            "atm_vol": {f"{d}d": 100.0 * cm.get(f"atm_vol_{d}d", np.nan) for d in (7, 30, 60, 90, 180)},
            "rr25_30d": 100.0 * cm.get("rr25_30d", np.nan), "bf25_30d": 100.0 * cm.get("bf25_30d", np.nan),
            "term_slope_30_90": 100.0 * cm.get("term_slope_30_90", np.nan),
            "front_expiry": metrics.get("front_expiry"), "iv_rank": metrics.get("iv_rank"),
        },
        "expiries": expiries,
        "term_structure": {"days": [e["days"] for e in expiries], "atm_vol": [e["atm_vol"] for e in expiries],
                           "expiry": [e["expiry"] for e in expiries], "grade": [e["grade"] for e in expiries]},
        "surface": {"max_days": max_days, "rows": rows},
        "smiles": [_smile(f, smile_points, extrapolate, market) for f in res.fits],
        "delta_grid": {"columns": [c[0] for c in DELTA_COLUMNS], "rows": [_delta_row(f) for f in res.fits]},
    }
    # vols, strikes and moves were rounded where built; remaining floats are kept at full precision
    return _json_safe(out)


def schema() -> dict:
    """The JSON Schema of ``web_payload`` (for front-end validation and contract tests)."""
    return json.loads(resources.files("mqvol").joinpath("schemas/surface_web.schema.json").read_text())


def _embed(payloads: list[dict]) -> str:
    """JSON for an inline <script>: cannot close the tag or start an HTML comment, whatever the strings."""
    s = json.dumps(payloads, allow_nan=False, separators=(",", ":"))
    return (s.replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")
            .replace("\u2028", "\\u2028").replace("\u2029", "\\u2029"))


def render_html(payloads: dict | list[dict], path=None, standalone: bool = True) -> str:
    """Self-contained page drawing one or more ``web_payload`` results (one tab per underlying).

    ``standalone`` gives a full HTML document; False gives the head and body content only, for a
    host that supplies the document skeleton.
    """
    payloads = [payloads] if isinstance(payloads, dict) else list(payloads)
    if not payloads:
        raise ValueError("no surfaces to render")
    tpl = resources.files("mqvol").joinpath("templates/surface_page.html").read_text()
    head, body = tpl.split("<!--BODY-->", 1)
    body = body.replace("/*__MQVOL_DATA__*/null", _embed(payloads)).replace("__PLOTLY_URL__", PLOTLY_URL)
    if standalone:
        html = ('<!doctype html>\n<html lang="en">\n<head>\n<meta charset="utf-8">\n'
                '<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">\n'
                f"{head}</head>\n<body>\n{body}</body>\n</html>\n")
    else:
        html = head + body
    if path:
        Path(path).write_text(html, encoding="utf-8")
    return html
