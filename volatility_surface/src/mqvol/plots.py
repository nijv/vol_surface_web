"""Matplotlib figures of the fitted smiles."""
from __future__ import annotations

import numpy as np

from .pipeline import SmileResult
from .web import surface_mesh


def plot_smiles(res: SmileResult, max_panels: int = 12, path=None):
    """Grid of panels, one per expiry: bid/ask IV bars, mid IV dots, ask-only quotes and the fit."""
    import matplotlib.pyplot as plt

    fits = res.fits
    if len(fits) > max_panels:  # spread the panels evenly across the term structure
        fits = [fits[i] for i in np.linspace(0, len(fits) - 1, max_panels).round().astype(int)]
    ncol = 4
    nrow = int(np.ceil(len(fits) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(4 * ncol, 3 * nrow), squeeze=False)
    slices = dict(res.market.slices())
    label = "eSSVI" if res.model == "essvi" else "SVI"
    for ax, f in zip(axes.flat, fits):
        g = slices[f.expiry_dt]
        ax.vlines(g["k"], 100 * g["iv_bid"], 100 * g["iv_ask"], color="0.7", lw=1, label="bid/ask")
        ax.plot(g["k"], 100 * g["iv_mid"], ".", color="0.3", ms=3, label="mid")
        b = res.market.bounds_for(f.expiry_dt)
        if len(b):
            ax.plot(b["k"], 100 * b["iv_ask"], "v", color="0.6", ms=3, label="ask only")
        lo = min(g["k"].min(), b["k"].min() if len(b) else np.inf)
        hi = max(g["k"].max(), b["k"].max() if len(b) else -np.inf)
        kk = np.linspace(lo, hi, 300)
        ax.plot(kk, 100 * f.params.implied_vol(kk, f.T), color="C0", lw=1.5, label=label)
        ax.set_title(f"{f.expiry_dt.date()}  ({f.T * 365:.0f}d)  rmse {f.rmse_iv_bp:.0f}bp  [{f.grade}]", fontsize=9)
        ax.set_xlabel("k = ln(K/F)", fontsize=8)
        ax.set_ylabel("implied vol (%)", fontsize=8)
        ax.tick_params(labelsize=7)
    for ax in list(axes.flat)[len(fits):]:
        ax.axis("off")
    axes.flat[0].legend(fontsize=7)
    fig.suptitle(f"{res.market.chain.underlying}: {label} smiles ({res.market.chain.source})")
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=130)
    return fig


def plot_surface_3d(res: SmileResult, max_days: float = 180.0, n_strikes: int = 160, path=None,
                    title: str | None = None, cmap: str = "rainbow", view=(24, -56),
                    moneyness_levels=(0.90, 0.95, 1.00, 1.05, 1.10), n_skews: int = 5,
                    extrapolate: float = 0.25, n_maturities: int = 90):
    """Dark 3D surface for the app: implied vol over strike and days to expiry.

    The mesh is ``web.surface_mesh`` (standardised moneyness over the quoted range widened by
    ``extrapolate``): far extrapolation of a short expiry is meaningless and would swamp the colour
    scale, which uses quoted values only. Extrapolated cells are faded. The left wall shows the
    term structure at fixed moneyness K / F, the back wall the skew of a few expiries (quoted range
    only). Short expiries are at the back, as on most trading platforms.
    """
    import matplotlib.pyplot as plt
    from matplotlib import cm, colors

    m = surface_mesh(res, max_days=max_days, n_strikes=n_strikes, extrapolate=extrapolate,
                     n_maturities=n_maturities)
    fits, Tg, KK, Zs, quoted = m["fits"], m["T"], m["strike"], m["iv"], m["quoted"]
    days = np.array([f.T * 365.0 for f in fits])
    DD = np.repeat((Tg * 365.0)[:, None], n_strikes, axis=1)
    lo, hi = float(KK.min()), float(KK.max())
    # quoted skews for the back wall, on a strike grid
    K = np.linspace(lo, hi, 400)
    Z = np.array([100.0 * f.implied_vol(np.log(K / f.forward)) for f in fits])
    quoted_rows = np.array([(np.log(K / f.forward) >= f.k_min) & (np.log(K / f.forward) <= f.k_max) for f in fits])

    norm = colors.Normalize(vmin=float(np.nanmin(Zs[quoted])), vmax=float(np.nanmax(Zs[quoted])))
    cmapf = plt.get_cmap(cmap)
    face = cmapf(norm(Zs))
    face[..., 3] = np.where(quoted, 0.95, 0.28)

    fg, grid_c = "#e8e8e8", (0.45, 0.45, 0.45, 0.6)
    fig = plt.figure(figsize=(13, 8.2), facecolor="black")
    ax = fig.add_axes([0.0, 0.0, 0.86, 0.86], projection="3d", facecolor="black")
    ax.plot_surface(KK, DD, Zs, facecolors=face, rstride=1, cstride=1, linewidth=0, antialiased=False, shade=False)

    # term structure on the left wall, skew on the back wall (short expiries), both set off the surface
    wall_d = float(days.max())
    x_wall, y_wall = lo - 0.06 * (hi - lo), -0.06 * wall_d
    for m in moneyness_levels:
        iv = np.array([100.0 * float(f.implied_vol(np.log(m))) for f in fits])
        ok = np.array([f.k_min <= np.log(m) <= f.k_max for f in fits])
        if ok.sum() >= 2:
            ax.plot(np.full(ok.sum(), x_wall), days[ok], iv[ok], color=cmapf(norm(np.nanmean(iv[ok]))), lw=2.0)
    for i in np.unique(np.linspace(0, len(fits) - 1, min(n_skews, len(fits))).round().astype(int)):
        ok = quoted_rows[i]
        if ok.sum() >= 2:
            ax.plot(K[ok], np.full(ok.sum(), y_wall), Z[i, ok], color=cmapf(norm(np.nanmean(Z[i, ok]))), lw=2.0)
    zmax = float(np.nanmax(Zs))
    ax.text(x_wall, wall_d * 0.5, zmax * 1.1, "Term Structure", color=fg, fontsize=11, zdir="y")
    ax.text((lo + hi) / 2, y_wall, zmax * 1.1, "Skew", color=fg, fontsize=11, zdir="x")

    ax.set_xlim(x_wall, hi)
    ax.set_ylim(wall_d, y_wall)   # short expiries at the back
    ax.set_zlim(0.0, zmax * 1.05)
    ax.set_xlabel("Strike Price", color=fg, labelpad=12)
    ax.set_ylabel("Expiration (days)", color=fg, labelpad=12)
    ax.set_zlabel("Implied Vol (%)", color=fg, labelpad=8)
    for a in (ax.xaxis, ax.yaxis, ax.zaxis):
        a.set_pane_color((0, 0, 0, 0))
        a._axinfo["grid"].update(color=grid_c, linewidth=0.6)
        a.line.set_color(grid_c)
    ax.tick_params(colors=fg, labelsize=9)
    ax.view_init(*view)

    sm = cm.ScalarMappable(norm=norm, cmap=cmapf)
    cax = fig.add_axes([0.89, 0.12, 0.022, 0.66])
    cb = fig.colorbar(sm, cax=cax)
    cb.ax.tick_params(colors=fg, labelsize=9)
    cb.outline.set_edgecolor(fg)
    chain = res.market.chain
    fig.text(0.015, 0.95, title or f"Volatility Surface for {chain.underlying}", color="white", fontsize=22,
             fontweight="bold", va="top")
    ts = chain.valuation_time.tz_convert("America/New_York").strftime("%Y-%m-%d %H:%M ET")
    fig.text(0.015, 0.895, f"Timestamp: {ts}", color=fg, fontsize=14, va="top")
    fig.text(0.015, 0.02, "Faded: extrapolated beyond quoted strikes  ·  arbitrage-free surface", color="#8a8a8a",
             fontsize=9)
    if path:
        fig.savefig(path, dpi=140, facecolor="black")
    return fig
