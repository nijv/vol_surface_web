"""Benchmark eSSVI against raw SVI on saved CBOE option-chain snapshots.

    python benchmarks/run_benchmark.py fetch DIR TICKER [TICKER ...]       # save CBOE snapshots
    python benchmarks/run_benchmark.py run DIR [DIR ...] --tickers ... [--out CSV]

``fetch`` downloads the free delayed CBOE chain of each ticker, one at a time with a pause
(CBOE rate-limits parallel requests), and saves the raw JSON as DIR/<TICKER>.json. CBOE's
delayed data is for personal use, so snapshots are not committed.

``run`` fits, for every ticker and snapshot, the default eSSVI surface and raw SVI per expiry
(on expiries with at least 5 quotes), and reports:
  - expiries fitted, RMSE vs mid IVs (bp of vol) and % of quotes inside bid-ask;
  - held-out quality: every 4th quote of expiries with >= 8 quotes is removed, both models are
    refitted on the rest and scored on the removed quotes;
  - % of ask-only (zero-bid) quotes priced at or below the ask;
  - the independent arbitrage verifier (arbitrage_verifier.py): butterfly, calendar and
    price-space failures;
  - fit time.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from arbitrage_verifier import verify_surface  # noqa: E402

from volsurf import Config  # noqa: E402
from volsurf.data import CboeProvider  # noqa: E402
from volsurf.data.cboe import validate_ticker  # noqa: E402
from volsurf.essvi import SliceData, fit_essvi  # noqa: E402
from volsurf.preprocessing import build_market_data  # noqa: E402
from volsurf.config import REFINE_GRADES  # noqa: E402
from volsurf.refine import fit_surface  # noqa: E402
from volsurf.svi import fit_svi  # noqa: E402

SVI_MIN_QUOTES = 5


def fetch(out: Path, tickers: list[str], pause: float = 3.0):
    out.mkdir(parents=True, exist_ok=True)
    prov = CboeProvider()
    for t in tickers:
        t = validate_ticker(t)  # also makes the file name safe
        payload = prov._download(prov.url(t))
        (out / f"{t}.json").write_text(json.dumps(payload))
        print(t, "saved, CBOE timestamp (UTC):", payload.get("timestamp"), flush=True)
        time.sleep(pause)


def _slice_data(md):
    out = []
    for exp, g in md.slices():
        b = md.bounds_for(exp)
        out.append(SliceData(float(g["T"].iloc[0]), g["k"].to_numpy(), g["iv_mid"].to_numpy(), g["weight"].to_numpy(),
                             b["k"].to_numpy(dtype=float), b["iv_ask"].to_numpy(dtype=float), g["iv_ask"].to_numpy(dtype=float)))
    return out


def _fit(md, cfg):
    data = _slice_data(md)
    t0 = time.time()
    sf = fit_essvi(data, cfg.fit.loss, cfg.fit.ask_bounds)
    ess = [f.params for f in sf]
    t1 = time.time()
    t1b = time.time()
    grade = md.quality().set_index("expiry_dt")["grade"]
    eligible = [grade.get(e, "") in REFINE_GRADES[cfg.fit.refine] for e, _ in md.slices()]
    fits, method, _ = fit_surface(data, eligible, cfg.fit.loss, cfg.fit.ask_bounds)
    ref = [f.final for f in fits]
    t2 = time.time()
    svi = [fit_svi(d.k, d.iv, d.weight, d.T, cfg.fit.loss) if len(d.k) >= SVI_MIN_QUOTES else None for d in data]
    t4 = time.time()
    return {"eSSVI": (ess, t1 - t0), "eSSVI+SVI": (ref, t2 - t1b), "SVI": (svi, t4 - t2)}


def _quality(slices, md, quotes):
    exps = [e for e, _ in md.slices()]
    err, inside = [], []
    for exp, g in quotes.groupby("expiry_dt"):
        s = slices[exps.index(exp)]
        if s is None:
            continue
        iv = s.implied_vol(g["k"].to_numpy(), float(g["T"].iloc[0]))
        err.append(iv - g["iv_mid"].to_numpy())
        inside.append((iv >= g["iv_bid"].to_numpy() - 1e-12) & (iv <= g["iv_ask"].to_numpy() + 1e-12))
    if not err:
        return np.nan, np.nan
    e, ins = np.concatenate(err), np.concatenate(inside)
    return 1e4 * float(np.sqrt(np.mean(e**2))), 100 * float(ins.mean())


def _below_ask(slices, md):
    exps = [e for e, _ in md.slices()]
    ok = []
    for exp in exps:
        s, b = slices[exps.index(exp)], md.bounds_for(exp)
        if s is None or not len(b):
            continue
        ok.append(s.implied_vol(b["k"].to_numpy(dtype=float), float(b["T"].iloc[0])) <= b["iv_ask"].to_numpy(dtype=float) + 1e-9)
    return 100 * float(np.concatenate(ok).mean()) if ok else np.nan


def _holdout_split(md):
    train, test = [], []
    for _, g in md.quotes.groupby("expiry_dt"):
        idx = g.sort_values("k").index.to_numpy()
        if len(idx) >= 8:
            m = (np.arange(len(idx)) % 4) == 2
            train.extend(idx[~m]); test.extend(idx[m])
        else:
            train.extend(idx)
    return md.quotes.loc[train], md.quotes.loc[test]


def run(dirs: list[Path], tickers: list[str]) -> pd.DataFrame:
    cfg, rows = Config(), []
    for d in dirs:
        for t in tickers:
            p = d / f"{validate_ticker(t)}.json"
            if not p.exists():
                continue
            payload = json.loads(p.read_text())
            md = build_market_data(CboeProvider().parse(payload, t), cfg)
            fits = _fit(md, cfg)
            train, test = _holdout_split(md)
            fits_tr = _fit(dataclasses.replace(md, quotes=train), cfg) if len(test) else {}
            Ts = [float(g["T"].iloc[0]) for _, g in md.slices()]
            for name, (sl, sec) in fits.items():
                keep = [(s, T) for s, T in zip(sl, Ts) if s is not None]
                v = verify_surface([s for s, _ in keep], [T for _, T in keep]) if keep else None
                rmse, inside = _quality(sl, md, md.quotes)
                ho = _quality(fits_tr[name][0], md, test) if fits_tr else (np.nan, np.nan)
                rows.append({
                    "snapshot": d.name, "cboe_timestamp_utc": payload.get("timestamp"), "ticker": t, "model": name,
                    "expiries_fitted": len(keep), "expiries": len(sl), "quotes": len(md.quotes),
                    "rmse_bp": rmse, "inside_bid_ask_%": inside, "heldout_rmse_bp": ho[0], "heldout_inside_%": ho[1],
                    "ask_only_priced_below_ask_%": _below_ask(sl, md),
                    "butterfly_fail": v["butterfly_fail"] if v else np.nan, "calendar_fail": v["calendar_fail"] if v else np.nan,
                    "price_fail": v["price_fail"] if v else np.nan, "arbitrage_free": v["ok"] if v else np.nan,
                    "seconds": sec,
                })
            print(t, d.name, "done", flush=True)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fetch"); f.add_argument("dir"); f.add_argument("tickers", nargs="+")
    r = sub.add_parser("run"); r.add_argument("dirs", nargs="+"); r.add_argument("--tickers", nargs="+", required=True)
    r.add_argument("--out")
    a = ap.parse_args()
    if a.cmd == "fetch":
        fetch(Path(a.dir), a.tickers)
    else:
        df = run([Path(x) for x in a.dirs], a.tickers)
        if a.out:
            df.to_csv(a.out, index=False)
        pd.set_option("display.width", 250)
        print(df.drop(columns=["snapshot", "cboe_timestamp_utc"]).round(1).to_string(index=False))
