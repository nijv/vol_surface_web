"""Refresh a universe of underlyings in parallel, with a hard time limit per ticker.

Each ticker is fetched and fitted in a worker process (``refresh_one``): fit with the previous
record (sticky variant, stability anchors), ``publish.check``, ``publish.select`` against the last
good surface, and the app metrics of whatever is shown. Workers are long-lived (imports and the
compiled tree are loaded once); a worker that exceeds ``timeout`` seconds is terminated and
replaced (threads cannot be interrupted, processes can). A failure or timeout is contained to its
ticker, which keeps its last good surface while that is recent enough.

State between refreshes is plain JSON-safe dicts (``SmileResult.to_dict``), so the caller can keep
it in memory, a file or a database:

    state = {}
    out = run_universe(provider, ["SPX", "SPY", "AAPL"], state, history=MetricsHistory("hist.db"))
    out["SPY"]["published"], out["SPY"]["metrics"], out["SPY"]["status"]
"""
from __future__ import annotations

import logging
import multiprocessing as mp
import queue
import time
import traceback

import pandas as pd

from . import publish
from .config import Config
from .metrics import surface_metrics
from .pipeline import SmileResult, fit_smiles

log = logging.getLogger(__name__)


def refresh_one(provider, ticker: str, config: dict | None, previous: dict | None, last_good: dict | None,
                stability_weight: float = 0.0) -> dict:
    """Fetch, fit, check and select for one ticker. Returns a JSON-safe dict:
    status ("new" | "kept_last_good" | "none"), check, record (state for the next refresh),
    published (the surface to show, or None) and metrics (of the shown surface)."""
    cfg = Config.from_dict(config or {})
    t0 = time.time()
    chain = provider.fetch(ticker)
    res = fit_smiles(chain, cfg, previous=previous, stability_weight=stability_weight)
    good = SmileResult.from_dict(last_good) if last_good else None
    chk = publish.check(res, last=good, cfg=cfg.publish)
    shown, status = publish.select(res, chk, good, cfg=cfg.publish)
    return {"ticker": ticker, "status": status, "check": chk.to_dict(), "record": res.to_dict(),
            "published": shown.to_dict() if shown is not None else None,
            "metrics": surface_metrics(shown) if shown is not None else None,
            "seconds": round(time.time() - t0, 3), "error": None}


def _worker(provider, config, stability_weight, tasks, results):  # pragma: no cover - subprocess
    logging.basicConfig(level=logging.WARNING)
    while True:
        item = tasks.get()
        if item is None:
            return
        ticker, previous, last_good = item
        try:
            out = refresh_one(provider, ticker, config, previous, last_good, stability_weight)
        except Exception as e:  # noqa: BLE001 - contained per ticker
            out = {"ticker": ticker, "error": f"{type(e).__name__}: {e}", "trace": traceback.format_exc(limit=5)}
        results.put(out)


def _failed(ticker: str, error: str, last_good: dict | None, config: dict | None) -> dict:
    """A ticker that errored or timed out: keep its last good surface if it is recent enough."""
    cfg = Config.from_dict(config or {})
    good = SmileResult.from_dict(last_good) if last_good else None
    shown, status = publish.select(None, None, good, now=pd.Timestamp.now(tz="UTC"), cfg=cfg.publish)
    return {"ticker": ticker, "status": status, "check": None, "record": None,
            "published": shown.to_dict() if shown is not None else None,
            "metrics": surface_metrics(shown) if shown is not None else None, "seconds": None, "error": error}


def run_universe(provider, tickers: list[str], state: dict | None = None, config: dict | None = None,
                 workers: int = 4, timeout: float = 120.0, stability_weight: float = 0.0,
                 history=None) -> dict:
    """Refresh every ticker; returns {ticker: result} (see refresh_one) and updates ``state``
    ({ticker: {"record": ..., "last_good": ...}}) in place. With ``history`` (a MetricsHistory),
    newly published surfaces are recorded and their metrics get IV rank / percentile."""
    state = {} if state is None else state
    Config.from_dict(config or {})                    # fail fast on a bad config, in the parent
    ctx = mp.get_context("spawn")
    results = ctx.Queue()
    pending = list(dict.fromkeys(tickers))            # unique, in order
    out: dict = {}
    slots = []                                        # [process, task queue, ticker or None, start]

    def start_worker():
        tq = ctx.Queue()
        p = ctx.Process(target=_worker, args=(provider, config, stability_weight, tq, results), daemon=True)
        p.start()
        return [p, tq, None, 0.0]

    try:
        slots = [start_worker() for _ in range(max(1, min(workers, len(pending))))]
        while pending or any(s[2] is not None for s in slots):
            for s in slots:                           # hand out work
                if s[2] is None and pending:
                    t = pending.pop(0)
                    st = state.get(t, {})
                    s[1].put((t, st.get("record"), st.get("last_good")))
                    s[2], s[3] = t, time.time()
            try:
                r = results.get(timeout=0.2)
            except queue.Empty:
                r = None
            if r is not None:
                t = r["ticker"]
                for s in slots:
                    if s[2] == t:
                        s[2] = None
                if r.get("error") and "status" not in r:
                    log.warning("refresh of %s failed: %s", t, r["error"])
                    r = _failed(t, r["error"], state.get(t, {}).get("last_good"), config)
                out[t] = r
            for i, s in enumerate(slots):             # enforce the time limit; replace dead workers
                if s[2] is None:
                    continue
                if not s[0].is_alive():               # crashed or killed (e.g. out of memory): no result coming
                    err = f"worker process died (exit code {s[0].exitcode})"
                elif time.time() - s[3] > timeout:
                    err = f"timeout after {timeout:.0f}s"
                    s[0].terminate()
                    s[0].join(5)
                else:
                    continue
                t = s[2]
                log.warning("refresh of %s failed: %s", t, err)
                out[t] = _failed(t, err, state.get(t, {}).get("last_good"), config)
                slots[i] = start_worker() if pending else [s[0], s[1], None, 0.0]
    finally:
        for s in slots:
            if s[0].is_alive():
                s[1].put(None)
        for s in slots:
            s[0].join(5)
            if s[0].is_alive():
                s[0].terminate()

    for t, r in out.items():                          # state and history, in the parent
        st = state.setdefault(t, {})
        if r.get("record") is not None:
            st["record"] = r["record"]
        if r["status"] == "new":
            st["last_good"] = r["published"]
        if history is not None and r.get("metrics") is not None:
            try:                                      # a history failure (e.g. a locked database)
                if r["status"] == "new":              # costs this ticker its IV rank, nothing more
                    history.record(r["metrics"])
                r["metrics"]["iv_rank"] = history.rank(r["metrics"])
            except Exception as e:  # noqa: BLE001 - contained per ticker
                log.warning("metrics history for %s failed: %s", t, e)
                r["metrics"]["iv_rank"] = None
                r["history_error"] = f"{type(e).__name__}: {e}"
    return out
