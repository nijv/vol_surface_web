# mqvol — implied volatility surfaces from option chains

Turns a raw listed-option chain into an **arbitrage-free volatility surface**: one smile per
expiry, linked across maturities, with no butterfly or calendar arbitrage at any strike. The
backbone is eSSVI; liquid expiries are refined into free raw SVI smiles under exact constraints.

```
raw chain ─► 1. clean ─► 2. forwards (parity) ─► 2b. de-Americanise ─► 3. OTM-equivalent quotes + IVs ─► 4. eSSVI ─► 5. SVI refinement
```

1. **Cleaning** (`preprocessing/cleaning.py`). Drops crossed quotes, quotes with no ask, duplicates,
   OCC adjusted contracts (non-standard deliverables, e.g. `AAPL1`), AM expiries that share a date
   with a PM expiry (SPX vs SPXW: 6.5 hours apart, their quotes often cross) and expiries that are too
   short or too long. Zero bids are kept (see step 3). Every drop is counted in a `CleaningReport`.
2. **Forwards** (`preprocessing/forwards.py`). `C − P = DF·(F − K)`, so a weighted regression of
   `C_mid − P_mid` on `K` gives the discount factor and the forward the market is pricing. With a
   rate curve on the chain (`OptionChain.rates`), DF comes from the curve and only F from parity.
   - **2b. De-Americanisation** (`preprocessing/american.py`). Single stocks and ETFs are American.
     Each quote is replaced by its European equivalent: the vol at which a Leisen–Reimer tree
     reproduces the American price, priced with Black-76. The early-exercise premium is American
     minus European on the same tree (control variate), Richardson-extrapolated over 101 and 203
     steps: within ~1e-3 of a 40,000-step reference on a 100 stock (< 0.01 vol points). Discrete
     dividends (`OptionChain.dividends`) use the escrowed-dividend model; the residual carry is set
     so the tree reproduces the parity forward, and forward and conversion are iterated to a fixed
     point. Quotes priced below their exercise value are not prices and are dropped (counted).
3. **Quotes and implied vols** (`preprocessing/quotes.py`, `black.py`). Every strike is priced as its OTM
   option. On illiquid names market makers often bid only the ITM side, so ITM quotes are converted to
   OTM-equivalent quotes through parity and merged with the direct quote (tightest band wins; the direct
   quote wins when they disagree, which covers the early-exercise premium of American ITM puts).
   Two-sided quotes are fitted with weight `1 / (ask IV − bid IV)` (floor, no cap). Quotes with an ask
   but no bid become **upper bounds**. Each expiry gets a data-quality grade (`high` / `medium` / `low`).
4. **eSSVI surface** (`essvi.py`). Each expiry is an SSVI slice `(θ, ψ, ρ)` (Hendriks & Martini 2019),
   fitted in increasing maturity with **hard** constraints (Corbetta et al. 2019): Gatheral–Jacquier
   butterfly conditions `ψ(1+|ρ|) ≤ 4`, `ψ²(1+|ρ|) ≤ 4θ`, and no crossing of total variance with the
   previous expiry. Ask-only quotes cap the model price when that does not drag the smile off the
   two-sided market. The surface is re-checked numerically after every fit (`check_surface`).
   An expiry needs 3 two-sided quotes (raw SVI needs 5). Per-expiry raw SVI (`svi.py`, *not*
   arbitrage free) remains available as `fit.model = "svi"`.
5. **SVI refinement** (`refine.py`, `arbitrage.py`). Expiries graded `high` (`fit.refine`) are refitted
   as free 5-parameter raw SVI smiles, in maturity order, each above the final smile before it. The
   optimiser imposes butterfly and calendar constraints on a grid (analytic Jacobians); every
   candidate is then **certified on the whole real line**: dense search with local refinement on a
   finite range, and explicit bounds that prove the property beyond it (`arbitrage.py`). Where a
   certificate fails, that k is added to the constraints and the fit is redone (cutting planes). A
   candidate replaces the eSSVI slice only if it passes and fits better. Beyond a slice's own strikes
   its wings are extrapolation, yet every later expiry must lie above them, so there the slice stays
   below the next expiry's eSSVI slice and its wing slopes are no steeper. The refined surface
   ("svi_capped") is published only if no expiry fits worse than under pure eSSVI by more than 25%;
   otherwise pure eSSVI is published (`SmileResult.method`). See "Wing extrapolation" below for
   what this costs in the far wings and why a looser variant was removed.

![spx surface](figures/spx_surface_3d.png)

`plots.plot_surface_3d(res)` draws the surface for the app (SPX, CBOE snapshot of 21 Oct 2026 above):
term structure at fixed moneyness on the left wall, skews on the back wall, and the wings beyond
each expiry's quoted strikes faded. `plots.plot_smiles(res)` draws the per-expiry fit against the
quotes:

![synthetic](figures/synthetic_smiles.png)

### Results on CBOE snapshots of 21 Oct 2026

`benchmarks/results/cboe_2026-10-21.csv` (held-out: every 4th quote removed, refitted, scored on it):

| | eSSVI only | **eSSVI + SVI (default)** | raw SVI per expiry |
|---|---|---|---|
| SPX (52 expiries): RMSE vs mids, % inside bid-ask | 51.4 bp, 8% | **24.8 bp, 28%** | 14.5 bp, 34% |
| SPY (32): RMSE, % inside | 52.4 bp, 10% | **45.5 bp, 12%** (held-out 34.1 bp, 19%) | 18.4 bp, 29% |
| QQQ / AAPL / TSLA: % inside | 40 / 74 / 38 | **47 / 81 / 47** | 57 / 92 / 68 |
| Surfaces failing the independent verifier (9 tickers) | 0 | **0** | 9 |

Raw SVI fits each expiry alone and is not a surface: it has butterfly or calendar arbitrage on every
ticker (SPX: 9 butterfly, 22 calendar failures). Thin names (KAI, USLM, SLX, COPX) have no `high`
expiries and keep the eSSVI surface; de-Americanisation brought KAI from 237 bp to 45 bp. SPY's
held-out row is better than its full fit because the reduced chain selected the look-ahead variant
and the full chain the capped one (see "Method switches" below).

### Why eSSVI rather than raw SVI (8 Oct 2026, before refinement and de-Americanisation)

Tested on CBOE delayed quotes of 8 Oct 2026 for 10 illiquid names (EWS, EPOL, THD, FXF, SLX, PBW,
KAI, USLM, SXI, LWAY) plus COPX, SPY and SPX:

| | raw SVI per expiry | eSSVI (this package) |
|---|---|---|
| Illiquid names with a surface (PR #142 data step / this data step) | 4/10 / 9/10 | 4/10 / 10/10 |
| Illiquid expiries fitted (this data step) | 22 of 28 | 28 of 28 |
| Illiquid names with butterfly or calendar arbitrage | 7 of the 9 fitted | 0 |
| SPX: RMSE vs mids / arbitrage | 10.6 bp / 3 butterfly + 24 calendar | 44.4 bp / none |
| Fit time, SPX (57 expiries) | 8.5 s | 3.4 s |

On liquid indices raw SVI fits mids about 4× more tightly, but with arbitrage between expiries. An
unconstrained 3-parameter SSVI slice also lands at ~44 bp on SPX, so the gap is the shape of the
family, not the constraints: hence step 5.

## Quick start

```bash
cd volatility_surface
pip install -e ".[dev]"
python examples/demo.py              # synthetic Heston market, offline, known truth
python examples/demo.py cboe SPX     # free ~15-min delayed CBOE chain (needs internet)
                                     # both write output/<TICKER>_surface.html: open it in a browser
pytest                               # 96 tests
```

```python
from mqvol import fit_smiles
from mqvol.data import SyntheticProvider

res = fit_smiles(SyntheticProvider().fetch("SYN"))
print(res.summary())                  # one row per expiry: ATM vol, fit error, grade, svi_* params (every
                                      # slice as raw SVI), essvi_* backbone, slice_model
res.arbitrage_free                    # butterfly and calendar, certified at every k
res.method                            # "svi_capped" or "essvi" (see step 5)
res.market.quotes                     # fitted quotes with k, iv_bid, iv_mid, iv_ask
res.market.bounds                     # ask-only quotes (upper bounds)
res.market.quality()                  # data-quality grade per expiry

# intraday refresh: sticky variant choice, each expiry pulled toward the last published parameters
res2 = fit_smiles(new_chain, previous=res, stability_weight=0.05)
```

## Publishing to users

```python
from mqvol import fit_smiles, publish

res = fit_smiles(chain, previous=last_record)        # last_record: res.to_dict() of the last refresh
chk = publish.check(res, last=last_good)             # blocking reasons + warnings
shown, status = publish.select(res, chk, last_good)  # "new" | "kept_last_good" | "none"
store(res.to_dict())                                 # JSON-safe, versioned (schema_version)
```

- `to_dict()` is the output contract: per expiry the raw SVI parameters (every slice), the eSSVI
  backbone, forward, discount factor, grade, fit statistics and the quoted strike range.
  `SmileResult.from_dict` restores it, so the sticky variant choice and the stability anchors
  survive restarts.
- `publish.check` blocks a surface that is not certified arbitrage free, that shows a high-grade
  expiry (or too many expiries) on the fallback slice (a fallback the SVI refinement then fitted to
  the expiry's own quotes does not count), whose spot lags the option snapshot
  (`OptionChain.spot_time`) or whose quotes are mostly stale (`quote_time`, older than
  `cleaning.max_quote_age_seconds`). It warns on low-grade expiries, large ATM moves and variant
  changes. `publish.select` keeps the last good surface for `publish.max_last_good_age_minutes`.
- **0DTE and early closes.** Expiries are kept down to 1 hour before settlement. PM settlement is at
  13:00 on NYSE early-close days (`cleaning.early_close_dates`; extend it every year) unless the feed
  gives `expiry_time`.

## Web output

```python
from mqvol.web import web_payload, render_html

payload = web_payload(res, metrics=out["metrics"], check=chk, status=status)  # JSON for the front end
render_html([payload_spx, payload_spy], "surfaces.html")                      # reference page
```

- `web_payload` is display-ready data, so the front end needs no model code: the 3D mesh (strike x
  days x IV), each expiry's smile with a `quoted` mask (extrapolated parts drawn dashed), IV by
  forward delta (10-delta put to 10-delta call), the term structure, the headline metrics and the
  publish state. Vols are in percent, rounded to 0.01; every value is finite or `null`.
- The contract is the JSON Schema `src/mqvol/schemas/surface_web.schema.json` (`mqvol.web.schema()`);
  the tests validate payloads against it. A large chain (SPX, 52 expiries) is about 300 kB, 90 kB
  gzipped; `include_quotes=True` adds the market bid / ask / mid IVs (check the data licence first).
- `render_html` writes a self-contained page (Plotly from a pinned CDN build) with the 3D surface,
  skew, term structure, expiry table and headline numbers: a working reference for the front-end
  team, not the production UI. Payload strings are escaped so no data can break out of the page's
  script.

## Metrics, history and the refresh runner

- `metrics.surface_metrics(res)`: per expiry the ATM IV, IV at 10/25/50-delta puts and calls (with
  their strikes and whether they are inside the quotes), 25-delta risk reversal and butterfly, and
  the expected move (1 sd and ATM straddle); at constant maturities (7/30/60/90/180 days) the ATM IV,
  and the 30-day 25-delta skew. Deltas are undiscounted Black forward deltas; constant maturities
  interpolate total variance linearly in time.
- `history.MetricsHistory(path)`: daily constant-maturity metrics per underlying in SQLite; `rank()`
  gives the IV rank and IV percentile of the 30-day ATM IV over 252 days (None below 20 days).
- `runner.run_universe(provider, tickers, state, config, workers, timeout, history=...)`: refreshes
  tickers in parallel worker processes with a hard time limit per ticker. A failure or timeout
  stays contained to its ticker, which keeps its last good surface while it is recent.
- CI: `.github/workflows/volatility-surface.yml` runs the tests on Python 3.10 / 3.12 / 3.13 for
  every PR that touches `volatility_surface/`; locally `make vol-test`.

## Data sources

| Provider | Use |
|---|---|
| `synthetic` | Heston market with realistic defects and a known truth, for tests and demos |
| `cboe` | free full chain with real bid/ask (~15 min delayed) |

Every provider returns the same `OptionChain` schema (`data/schema.py`), so adding a vendor
only means writing one adapter. For single stocks and ETFs the adapter should also fill
`dividends` (columns `ex_date`, `amount`) and `rates` (columns `T`, `rate`, continuously
compounded): without them all carry is implied from parity as a continuous yield, so the
early exercise of calls just before an ex-date is not captured. Set `exercise = "american"` on
American contracts (the schema default is `"european"`) and `adjusted = True` on contracts with a
non-standard deliverable when the feed flags them.

The `cboe` provider reads the unofficial JSON behind CBOE's public delayed-quotes page
(`cdn.cboe.com/api/global/delayed_quotes/options/...`). That data is for personal use: use it for
development and testing only. Production runs must use licensed data through their own adapter.

## Results

**Synthetic Heston market** (14 expiries, 3 days to 2 years): arbitrage-free; within 21 bp of the
true Heston vols near the money; RMSE vs mids 10–30 bp (raw SVI: 5–13 bp, with one calendar
crossing). Forwards are recovered within 0.05%.

**Real SPX (CBOE snapshot, 8 Oct 2026, SPXW only, 40 expiries)**: arbitrage-free, ~44 bp RMSE.

![spx](figures/spx_smiles.png)

**Illiquid single stock (KAI, 4 expiries, 4–32 two-sided quotes each)**: grey triangles are asks with
no bid; the surface stays below them.

![kai](figures/kai_smiles.png)

## Known limitations

- **Fit on liquid smiles.** The refined surface is still ~2× looser than raw SVI on SPX/SPY mids; part of
  that is arbitrage in the quotes themselves (raw SVI's fit has 22 calendar crossings on SPX).
- **Speed.** A large chain takes 10–14 s end to end, almost all of it the SVI refinement
  (de-Americanisation of SPY: 4 s with the compiled numba tree, was 18 s in numpy); thin names
  1–2 s. Tickers are independent and can run in parallel. The tree is compiled once per install
  (~1.4 s, then cached).
- **Wing extrapolation (decision of 23 Oct 2026).** Near the money the published smile is within
  0.1–0.2 vol points of the quotes, but in the far wings it sits *below* the market: on the 20 Nov
  2026 expiry (CBOE, 21 Oct) by up to 1.65 vol points on SPX's put wing (61 of 73 quotes beyond 8%
  out of the money are below the bid), 1.7 on SPY and 1.9 on QQQ. Far out-of-the-money options
  therefore look somewhat cheaper on the surface than in the market. The cause is the wing cap
  above: it keeps every expiry calendar-compatible with the next one, at the price of conservative
  wings.
  A looser variant, "svi_lookahead" (wings bounded only by the asks of the next expiries), followed
  the wings more closely, but it lifted later expiries along with it: it failed the do-no-harm test
  (some expiry 25% worse than pure eSSVI) on all of SPX, SPY, QQQ, AAPL and TSLA, so it was computed
  and never published. Bounding its wings by the next expiries' mids instead of asks fitted SPX
  better on average (33.5 vs 44.5 bp RMSE) but still failed on every ticker. It was removed.
  Next step, when the paid feed gives several weeks of snapshots: judge refined variants on the
  whole surface instead of expiry by expiry, and measure the wing gap over many days before
  changing what subscribers see.
- **Variant switches between refreshes.** Admissibility of a variant can flip on a single quote (on SPY
  even between two refreshes of the same snapshot). Pass the last result as `previous`: the variant is
  then sticky (`refine.fit_surface`): it steps down at once when it fails, and up only after the
  tighter variant has qualified, 5% cheaper, on 3 refreshes in a row (`SmileResult.method_streak`).
- **Extrapolated wings.** Each expiry reports its quoted range (`k_quoted_min/max`,
  `strike_quoted_min/max` in `summary()`); beyond it the smile is extrapolation and should be shown
  as such.
- **American options without a dividend schedule.** All carry is a continuous yield; pass
  `OptionChain.dividends` from the data feed for single stocks.
- **Ask bounds are conditional.** When honouring an ask would push the smile out of the two-sided
  market (stale or tick-rounded asks), it is not enforced and the expiry is flagged `above ask`.
- **Stability.** A sequential fit lets a change at the short end ripple into later expiries;
  `stability_weight` damps this on refreshes (largest jump on USLM 1.5 → 0.6 vol pts at 0.2), but it
  cannot hide genuinely new quotes.
- **Free data is stale** on thin names (several CBOE files were from the previous evening). Production
  needs licensed data and a quote-age check.
- **No quote-age check yet.** Quotes are used as received; the paid-feed adapter should drop quotes older
  than a threshold (per-quote timestamps are kept in `last_trade_time` when the feed has them).

## Layout

```
src/mqvol/
  data/            schema.py (common contract), base.py, synthetic.py, cboe.py
  preprocessing/   cleaning.py, clock.py (time to expiry), forwards.py, american.py, quotes.py
  black.py         Black-76 pricing and implied-vol solver
  essvi.py         eSSVI surface: slices, constrained sequential fit, arbitrage checks
  refine.py        SVI refinement of liquid expiries, fit_surface() (method selection)
  publish.py       checks before a surface reaches users, keep-last-good
  metrics.py       ATM term structure, skew, IV by delta, expected move
  history.py       daily metric history (SQLite), IV rank / percentile
  runner.py        parallel refresh of a universe with per-ticker timeouts
  arbitrage.py     butterfly / calendar certificates for raw SVI and SSVI slices (all k)
  svi.py           raw SVI model, fit and butterfly check (fit.model = "svi")
  pipeline.py      fit_smiles(): the end-to-end flow
  plots.py         smile charts and the 3D surface (PNG)
  web.py           JSON payload for the web front end, reference HTML page
  schemas/         JSON Schema of the web payload
  templates/       the reference page
configs/default.toml
examples/demo.py
benchmarks/        independent arbitrage verifier, eSSVI vs SVI benchmark and results
figures/           charts used in this README
tests/
```
