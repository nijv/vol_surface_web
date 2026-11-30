# Benchmarks

- `arbitrage_verifier.py`: an independent static-arbitrage checker that shares no code with
  `volsurf`. Per slice it checks the Gatheral–Jacquier density factor `g(k) >= 0` (dense grid,
  local refinement, analytic wing limits), Lee's moment bound (wing slopes strictly below 2) and
  `w > 0`. Per pair of expiries it checks the calendar condition `w_j(k) >= w_i(k)` at every k,
  wing asymptotes included. In price space it checks that normalised Black call prices are
  non-increasing and convex in strike, stay within their bounds, and do not decrease with
  maturity. Its self-tests and a check of every fitted surface run in
  `tests/test_arbitrage_verifier.py`.
- `run_benchmark.py`: fetches CBOE snapshots and compares pure eSSVI, the default surface (eSSVI
  with SVI refinement, `refine.fit_surface`) and raw SVI per expiry. It reports fit, held-out
  quotes, the ask check, the verifier result and fit time.

```bash
python benchmarks/run_benchmark.py fetch snaps/2026-10-08 EWS EPOL THD FXF SLX PBW KAI USLM SXI LWAY COPX SPY SPX
python benchmarks/run_benchmark.py run snaps/2026-10-08 --tickers EWS EPOL THD FXF SLX PBW KAI USLM SXI LWAY COPX SPY SPX --out results.csv
```

`results/cboe_2026-10-21.csv` is the run of this version on snapshots taken around 13:26 New York
time on 21 Oct 2026 (SPX, SPY, QQQ, AAPL, TSLA, KAI, USLM, SLX, COPX); see the main README for the
summary. Its "eSSVI+SVI" rows are the published surface.

`results/cboe_2026-10-08.csv` is the run of the previous version (before SVI refinement and
de-Americanisation) on CBOE snapshots taken at 11:04 New York time on
8 Oct 2026 (10 illiquid names, COPX, SPY, SPX). The snapshots are not committed because CBOE
delayed data is for personal use. The free feed refreshes thin names irregularly, so some of
those files date from the previous evening (`cboe_timestamp_utc` column).

| | raw SVI per expiry | eSSVI |
|---|---|---|
| Illiquid names with a surface | 9/10 | 10/10 |
| Illiquid expiries fitted | 22 of 28 | 28 of 28 |
| Illiquid names failing the verifier | 7 of 9 | 0 |
| COPX / SPY / SPX failing the verifier | all three | none |
| SPX RMSE vs mids, held-out RMSE (bp) | 10.6, 10.4 | 44.4, 43.5 |
