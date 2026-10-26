# vol_surface_web

Arbitrage-free implied-volatility surfaces (eSSVI backbone with SVI refinement) and the web page that
shows them.

| Folder | What it is |
|---|---|
| `volatility_surface/` | The `mqvol` Python package: option-chain cleaning, de-Americanisation, eSSVI/SVI fitting, arbitrage checks, metrics, publish checks and the web JSON export. Full documentation in `volatility_surface/README.md`. |
| `site/` | The password-protected Cloudflare Pages site built from the package's page (Bergoom typeface, login middleware, security headers). |

## Quick start

```bash
cd volatility_surface
python -m venv .venv && . .venv/bin/activate
pip install -e ".[dev]"
MPLBACKEND=Agg python -m pytest -q
```

## Site

```bash
cd site
PYTHONPATH=../volatility_surface/src python build.py payloads.json   # writes public/index.html
npx wrangler@3.114.0 pages deploy public --project-name menthorq-vol-surface --branch main
```

The login comes from the Pages secrets `SITE_USER` and `SITE_PASSWORD` (locally `site/.dev.vars`,
never committed). CBOE delayed data is licensed for personal use, so snapshots, payloads and the
built page stay out of the repository.
