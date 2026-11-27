# vol_surface_web

**Arbitrage-free implied-volatility surfaces from raw listed-option chains.** The surfaces are certified free of butterfly and calendar arbitrage at every strike, and a web page displays them.

![SPX volatility surface, CBOE snapshot of 21 Oct 2026](volatility_surface/figures/spx_surface_3d.png)

The `mqvol` package takes a noisy option chain and turns it into a surface you can publish:

- **Cleaning and forwards.** Removes crossed, stale and non-standard quotes, then recovers the discount factor and forward from put–call parity.
- **De-Americanisation.** Converts American quotes (stocks, ETFs) to European equivalents with a Leisen–Reimer tree compiled with numba.
- **eSSVI backbone.** Fits the expiries in sequence with hard no-arbitrage constraints (Gatheral–Jacquier, Hendriks–Martini, Corbetta et al.).
- **SVI refinement.** Refits liquid expiries as raw SVI, with each candidate *certified on the whole real line*: a dense search on a finite range plus analytic bounds beyond it, using cutting planes when a certificate fails.
- **Independent verification.** A separate checker that shares no code with the package re-checks every surface in implied-vol space and in price space.

Results on CBOE snapshots (SPX, SPY, QQQ, AAPL, TSLA and four illiquid names):

- The published surface passes the independent verifier on all 9 tickers.
- Raw SVI fitted per expiry fails it on all 9.
- Refinement tightens the fit on liquid names (SPX: 51 → 44 bp RMSE vs mids) without breaking that guarantee.
- The README lists the known limitations, with numbers (e.g. conservative far wings).

*Built during my quantitative research internship at MenthorQ and published with their permission.*

| Folder | What it is |
|---|---|
| `volatility_surface/` | The `mqvol` Python package: option-chain cleaning, de-Americanisation, eSSVI/SVI fitting, arbitrage certificates, metrics, publish checks and the web JSON export. Full documentation, method and benchmarks in [`volatility_surface/README.md`](volatility_surface/README.md). |
| `site/` | A Cloudflare Pages site built from the package's reference page, with a self-hosted Bergoom typeface, an optional login middleware and security headers. |

## Quick start

```bash
cd volatility_surface
python -m venv .venv && . .venv/bin/activate
pip install -e ".[dev]"
MPLBACKEND=Agg python -m pytest -q       # 99 tests
python examples/demo.py                  # synthetic Heston market, offline -> output/SYN_surface.html
python examples/demo.py cboe SPX         # free ~15-min delayed CBOE chain (needs internet)
```

## Site

```bash
cd site
PYTHONPATH=../volatility_surface/src python build.py payloads.json   # writes public/index.html
npx wrangler@3.114.0 pages deploy public --project-name <your-project> --branch main
```

The login comes from the Pages secrets `SITE_USER` and `SITE_PASSWORD` (locally `site/.dev.vars`,
never committed); without them the site refuses every request. CBOE delayed data is licensed for
personal use, so snapshots, payloads and the built page stay out of the repository.

## License

[MIT](LICENSE)
