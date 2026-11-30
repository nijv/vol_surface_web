# vol_surface_web

**Arbitrage-free implied-volatility surfaces from raw listed-option chains — calibrated, mathematically certified, and displayed in an interactive web viewer.**

**Live demo:** [vol-surface-web.pages.dev](https://vol-surface-web.pages.dev) *(SPX, SPY, QQQ, AAPL, TSLA, and KAI — no login required)*

![SPX volatility surface, CBOE snapshot of 21 Oct 2026](volatility_surface/figures/spx_surface_3d.png)

## Overview

Raw listed option quotes are noisy, asynchronous, and — for equities and ETFs — American-style. Fitting each expiry independently with standard smile models produces butterfly and calendar arbitrage across strikes and maturities.

This repository provides two components:

1. **`volsurf`** (`volatility_surface/`): an end-to-end Python library that cleans raw option chains, recovers forwards and discount factors, de-Americanises equity/ETF quotes, calibrates a globally arbitrage-free volatility surface (eSSVI backbone with cutting-plane raw SVI refinement), computes constant-maturity and delta-grid analytics, and exports a schema-validated web payload.
2. **Web Viewer** (`site/`): a static, dark-terminal interactive dashboard built with Plotly and a self-hosted Bergoom typeface — directly accessible with no login or password required.

## Calibration Pipeline

```text
raw chain ─► clean quotes ─► parity forwards ─► de-Americanise ─► eSSVI backbone ─► SVI refinement ─► certify & export
```

- **Quote cleaning & parity forwards.** Filters crossed, stale, zero-ask, and OCC-adjusted contracts, handles AM/PM settlement overlaps (e.g. SPX vs. SPXW), and recovers forwards and discount factors via put–call parity regression.
- **De-Americanisation.** Converts American equity and ETF quotes to European equivalents using a Numba-compiled Leisen–Reimer binomial tree with Richardson extrapolation (101/203 steps) and escrowed-dividend support.
- **Hard-constrained eSSVI backbone.** Calibrates expiries sequentially as SSVI slices under exact Gatheral–Jacquier butterfly constraints and non-crossing total-variance calendar constraints (Hendriks–Martini; Corbetta et al.).
- **Certified SVI refinement.** Refits liquid expiries as 5-parameter raw SVI smiles with analytic Jacobians and cutting-plane updates. Every candidate slice is **certified across the entire real line** using a dense finite-range search plus analytic wing bounds.
- **Independent arbitrage verifier.** A separate verifier (`benchmarks/arbitrage_verifier.py`) sharing zero code with `volsurf` re-checks every surface in both implied-volatility space (density factor, Lee's moment bound, calendar monotonicity) and Black-76 price space (monotonicity and convexity in strike, monotonicity in maturity).
- **Analytics & publish guards.** Computes constant-maturity ATM vols (7D–180D), 25-delta risk reversals/butterflies, expected moves, SQLite-backed IV rank/percentile, and keep-last-good publish gates.

## Benchmark Summary

Results on CBOE delayed option-chain snapshots (21 Oct 2026, `volatility_surface/benchmarks/results/cboe_2026-10-21.csv`), covering liquid indices/ETFs/stocks (SPX, SPY, QQQ, AAPL, TSLA) and four thin names (KAI, USLM, SLX, COPX):

| Metric | Pure eSSVI | **eSSVI + SVI (default)** | Raw SVI per expiry |
|---|---:|---:|---:|
| **SPX** (53 expiries) — RMSE vs. mids / % inside bid–ask | 51.5 bp / 8% | **44.5 bp / 13%** (42.8 bp held-out) | 14.5 bp / 34% |
| **SPY** (33 expiries) — RMSE vs. mids / % inside bid–ask | 52.9 bp / 9% | **46.2 bp / 12%** (44.3 bp held-out) | 18.4 bp / 29% |
| **QQQ / AAPL / TSLA** — % inside bid–ask | 40% / 74% / 38% | **47% / 81% / 47%** | 57% / 92% / 68% |
| **Independent verifier failures** (all 9 tickers) | 0 / 9 | **0 / 9** | 9 / 9 |

- **Zero arbitrage failures** across all 9 tickers (both liquid and illiquid), while unconstrained per-expiry raw SVI fails butterfly and/or calendar checks on every single ticker (32 price-space failures on SPX alone).
- **Tighter liquid fits** without sacrificing guarantees: refinement reduces SPX RMSE from 51.5 bp to 44.5 bp and improves in-spread hit rates across all liquid names.
- **Illiquid & American robustness:** de-Americanisation lowered KAI RMSE from 237 bp to 45 bp, and thin expiries fall back cleanly to the eSSVI surface.

Full methodology, charts, and documented trade-offs (including conservative far-wing extrapolation) are in [`volatility_surface/README.md`](volatility_surface/README.md).

## Interactive Web Viewer

The web interface (`volsurf.web.render_html` and `site/build.py`) renders a self-contained dark-terminal page from one or more JSON payloads:

- **3D Implied Volatility Surface** over strike and days to expiry with smooth standardised-moneyness meshing.
- **Per-Expiry Skew** distinguishing quoted ranges (solid) from extrapolated wings (dotted), with forward marker and optional bid/ask overlay.
- **Log-DTE Term Structure** color-coded by quote quality (`high` / `medium` / `low`); click any expiry to inspect its skew.
- **Expiry Monitor** with ATM IV, 25Δ put/call vols, 25Δ risk reversal & butterfly, 1-s.d. expected move, and keyboard shortcuts (`1–9`) to switch underlyings.

## Repository Structure

| Folder | Description |
|---|---|
| [`volatility_surface/`](volatility_surface/) | The `volsurf` Python package: option-chain preprocessing, de-Americanisation, eSSVI/SVI calibration, global arbitrage certificates, metrics, publish checks, JSON Schema, benchmarks, and 99 tests. |
| [`site/`](site/) | Static Cloudflare Pages site builder wrapping the package's HTML viewer with the self-hosted Bergoom typeface and security headers. |

## Quick Start

```bash
cd volatility_surface
python -m venv .venv && . .venv/bin/activate
pip install -e ".[dev]"

MPLBACKEND=Agg python -m pytest -q       # run the 99-test suite
python examples/demo.py                  # offline synthetic Heston market -> output/SYN_surface.html
python examples/demo.py cboe SPX         # ~15-min delayed CBOE chain -> output/SPX_surface.html
```

Open `volatility_surface/output/SYN_surface.html` (or `SPX_surface.html`) directly in any browser to inspect the interactive surface.

## Building & Deploying the Site

```bash
cd site
PYTHONPATH=../volatility_surface/src python build.py payloads.json   # writes public/index.html
npx wrangler@3.114.0 pages deploy public --project-name vol-surface-web --branch main
```

To preview locally without deploying, serve `site/public` (for example `python -m http.server -d public 8000`) and open `http://localhost:8000` directly — no username or password is required.

> Note: CBOE delayed option data is licensed for personal use only, so raw snapshots, payloads, and the generated `site/public/index.html` remain excluded from version control.

## License

[MIT](LICENSE)
