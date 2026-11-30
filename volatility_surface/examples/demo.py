"""Demo: raw chain -> clean quotes -> forwards -> implied vols -> arbitrage-free eSSVI surface.

    python examples/demo.py                 # synthetic Heston market (offline, known truth)
    python examples/demo.py cboe SPX        # free 15-min delayed CBOE chain (needs internet)
"""
import sys
from pathlib import Path

import pandas as pd

from volsurf import Config, fit_smiles
from volsurf.data import get_provider
from volsurf.plots import plot_smiles, plot_surface_3d
from volsurf.web import render_html, web_payload

pd.set_option("display.width", 200)

provider, ticker = (sys.argv[1], sys.argv[2]) if len(sys.argv) > 2 else ("synthetic", "SYN")
chain = get_provider(provider).fetch(ticker)
print("chain:", chain.summary())

cfg = Config.from_toml(Path(__file__).parents[1] / "configs" / "default.toml")
res = fit_smiles(chain, cfg)

print("\n1) cleaning:", res.market.report.to_dict())
print("\n2) forwards (put-call parity):")
print(pd.DataFrame([f.to_dict() for f in res.market.forwards.values()]).round(5).to_string(index=False))
print(f"\n3-4) implied vols + {res.model} fit per expiry:")
cols = ["expiry", "days", "n_quotes", "n_ask_only", "grade", "atm_vol_%", "rmse_iv_bp", "pct_within_ba",
        "pct_below_ask", "butterfly_free", "note"]
print(res.summary()[cols].round(2).to_string(index=False))
print("arbitrage free (butterfly + calendar):", res.arbitrage_free)

out = Path("output")
out.mkdir(exist_ok=True)
plot_smiles(res, path=out / f"{chain.underlying}_smiles.png")
plot_surface_3d(res, path=out / f"{chain.underlying}_surface_3d.png")
render_html(web_payload(res, include_quotes=True), out / f"{chain.underlying}_surface.html")
res.market.quotes.to_csv(out / f"{chain.underlying}_quotes_with_iv.csv", index=False)
print(f"\nsaved {out}/{chain.underlying}_smiles.png, _surface_3d.png, _surface.html (open in a browser)"
      " and _quotes_with_iv.csv")
