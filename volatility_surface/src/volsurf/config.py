"""All tunable settings in one place. Every field can be overridden from a TOML file
(see ``configs/default.toml``)."""
from __future__ import annotations

try:  # Python >= 3.11
    import tomllib
except ModuleNotFoundError:  # Python 3.10
    import tomli as tomllib
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path


LOSSES = {"soft_l1", "linear"}
REFINE_GRADES = {"none": (), "high": ("high",), "medium": ("high", "medium"), "all": ("high", "medium", "low")}
MODELS = {"essvi", "svi"}


class ConfigError(ValueError):
    pass


def _dates_ok(dates) -> bool:
    import datetime as _dt
    try:
        return all(_dt.date.fromisoformat(d) is not None for d in dates)
    except (TypeError, ValueError):
        return False


def _hhmm_ok(t) -> bool:
    try:
        h, m = (int(x) for x in str(t).split(":"))
        return 0 <= h < 24 and 0 <= m < 60
    except ValueError:
        return False


@dataclass
class CleaningConfig:
    # Drop expiries closer than this (calendar days). 1 hour keeps same-day (0DTE) expiries until
    # their last hour, when quotes thin out and the time to expiry dominates every error.
    min_days: float = 1.0 / 24.0
    max_years: float = 3.0           # drop expiries beyond this horizon
    max_std_moneyness: float = 4.0   # keep |k| <= n * atm_vol * sqrt(T)
    # Two-sided quotes needed to fit an expiry. eSSVI has 3 parameters per expiry; on illiquid
    # names many expiries only have 3-7 two-sided quotes once ITM quotes are recovered.
    min_quotes_per_expiry: int = 3
    use_itm_via_parity: bool = True  # turn ITM quotes into OTM-equivalent quotes (see quotes.py)
    am_settlement_time: str = "09:30"
    pm_settlement_time: str = "16:00"
    timezone: str = "America/New_York"
    # NYSE early closes: PM-settled options stop trading at early_close_time. Only dates confirmed
    # on the NYSE calendar are listed; extend each year (or let the provider set expiry_time).
    early_close_dates: list[str] = field(default_factory=lambda: [
        "2025-07-03", "2025-11-28", "2025-12-24", "2026-11-27", "2026-12-24"])
    early_close_time: str = "13:00"
    roots: list[str] = field(default_factory=list)  # e.g. ["SPXW"]; empty = all
    # When AM- and PM-settled contracts expire on the same date (SPX monthlies vs SPXW), keep
    # only the PM ones: 6.5 hours apart, the two smiles often cross in the quotes (different
    # settlement prints, staler monthly quotes), which no arbitrage-free surface can follow.
    same_day_keep_pm: bool = True
    # Quotes older than this at valuation_time are dropped (only when the feed gives quote_time).
    max_quote_age_seconds: float = 900.0
    # Drop OCC adjusted series (root = standard root + digit, e.g. AAPL1, SPY7) in addition to
    # contracts the provider marks ``adjusted``: their deliverable is not 100 shares.
    drop_adjusted_roots: bool = True


@dataclass
class ForwardConfig:
    max_pairs: int = 20          # put/call pairs closest to ATM used in the parity regression
    min_pairs: int = 3
    rate_min: float = -0.02      # implied rates outside these bounds are rejected
    rate_max: float = 0.15
    max_log_fwd_spot: float = 0.25
    short_end_years: float = 0.08  # below this, DF comes from fallback_rate (the parity slope is too noisy)
    fallback_rate: float = 0.04
    fallback_div_yield: float = 0.0


@dataclass
class AmericanConfig:
    # Convert American quotes (single stocks, ETFs) into European-equivalent quotes before the
    # fit (preprocessing/american.py), using the chain's dividends and rates when it has them.
    deamericanize: bool = True
    # The forward implied from American quotes is biased by the early-exercise premium, and the
    # conversion depends on the forward: iterate the two on the parity pairs until the forward
    # moves by less than forward_tol (relative), at most this many times.
    iterations: int = 30
    forward_tol: float = 1e-8   # 1e-8 relative moves the IVs by well under 0.01 bp


@dataclass
class FitConfig:
    # Weight = 1 / (ask IV - bid IV) with this floor and no cap: capping the spread gives junk
    # deep-ITM quotes with 100+ vol-point spreads the weight of a good quote.
    min_iv_spread: float = 0.004
    loss: str = "soft_l1"         # robust loss ("linear" = plain least squares)
    model: str = "essvi"          # "essvi" (arbitrage-free surface) or "svi" (per-expiry raw SVI)
    ask_bounds: bool = True       # eSSVI: zero-bid quotes cap the model price at the ask
    # eSSVI: refine slices of at least this data-quality grade into free raw SVI under exact
    # no-arbitrage constraints (see refine.py); "none" keeps the pure eSSVI surface.
    refine: str = "high"


@dataclass
class PublishConfig:
    """Rules of publish.check / publish.select (what reaches users)."""
    max_spot_lag_seconds: float = 60.0      # |spot_time - valuation_time| above this blocks
    max_fallback_share: float = 0.5         # share of expiries on the fallback slice above this blocks
    block_high_grade_fallback: bool = True  # any high-grade expiry on the fallback slice blocks
    max_stale_share: float = 0.5            # share of quotes dropped as stale above this blocks
    warn_atm_jump_vol_pts: float = 5.0      # ATM move vs the last surface above this is reported
    max_last_good_age_minutes: float = 30.0  # a blocked refresh keeps the last good surface this long


@dataclass
class Config:
    cleaning: CleaningConfig = field(default_factory=CleaningConfig)
    forwards: ForwardConfig = field(default_factory=ForwardConfig)
    american: AmericanConfig = field(default_factory=AmericanConfig)
    fit: FitConfig = field(default_factory=FitConfig)
    publish: PublishConfig = field(default_factory=PublishConfig)

    def to_dict(self) -> dict:
        return asdict(self)

    def validate(self) -> "Config":
        """Raise ConfigError on a value that would silently change the estimator or break a fit."""
        c, f, fw = self.cleaning, self.fit, self.forwards
        checks = [
            (f.loss in LOSSES, f"fit.loss must be one of {sorted(LOSSES)}, got {f.loss!r}"),
            (str(f.model).lower() in MODELS, f"fit.model must be one of {sorted(MODELS)}, got {f.model!r}"),
            (f.min_iv_spread > 0, "fit.min_iv_spread must be > 0"),
            (f.refine in REFINE_GRADES, f"fit.refine must be one of {sorted(REFINE_GRADES)}, got {f.refine!r}"),
            (c.min_days >= 0 and c.max_years > 0 and c.min_days / 365.0 < c.max_years,
             "cleaning.min_days / max_years must define a non-empty maturity range"),
            (c.max_std_moneyness > 0, "cleaning.max_std_moneyness must be > 0"),
            (_dates_ok(c.early_close_dates), "cleaning.early_close_dates must be YYYY-MM-DD strings"),
            (all(_hhmm_ok(t) for t in (c.am_settlement_time, c.pm_settlement_time, c.early_close_time)),
             "settlement / early-close times must be HH:MM"),
            (isinstance(c.min_quotes_per_expiry, int) and c.min_quotes_per_expiry >= 3,
             "cleaning.min_quotes_per_expiry must be an integer >= 3 (eSSVI has 3 parameters per expiry)"),
            (isinstance(fw.min_pairs, int) and fw.min_pairs >= 2 and fw.max_pairs >= fw.min_pairs,
             "forwards.min_pairs must be >= 2 and <= forwards.max_pairs"),
            (fw.rate_min < fw.rate_max, "forwards.rate_min must be < forwards.rate_max"),
            (fw.max_log_fwd_spot > 0 and fw.short_end_years >= 0, "forwards bounds must be positive"),
            (isinstance(self.american.iterations, int) and 1 <= self.american.iterations <= 50,
             "american.iterations must be an integer in 1..50"),
            (0 < self.american.forward_tol < 1e-3, "american.forward_tol must be in (0, 1e-3)"),
            (c.max_quote_age_seconds > 0, "cleaning.max_quote_age_seconds must be > 0"),
            (self.publish.max_spot_lag_seconds > 0 and self.publish.max_last_good_age_minutes >= 0,
             "publish time limits must be positive"),
            (0 <= self.publish.max_fallback_share <= 1 and 0 <= self.publish.max_stale_share <= 1,
             "publish shares must be in [0, 1]"),
        ]
        for ok, msg in checks:
            if not ok:
                raise ConfigError(msg)
        return self

    @classmethod
    def from_dict(cls, d: dict) -> "Config":
        cfg = cls()
        for k in d:
            if k not in {s.name for s in fields(cls)}:
                raise ConfigError(f"unknown config section {k!r}")
        for section in fields(cls):
            if section.name in d:
                sub = getattr(cfg, section.name)
                for k, v in d[section.name].items():
                    if not hasattr(sub, k):
                        raise ConfigError(f"unknown config key {section.name}.{k}")
                    default = getattr(sub, k)
                    # bool is an int subclass: check it first so "true" vs 1 mistakes are caught
                    if isinstance(default, bool) != isinstance(v, bool) or (
                            not isinstance(default, bool) and isinstance(default, (int, float))
                            and not isinstance(v, (int, float))) or (
                            isinstance(default, (str, list)) and not isinstance(v, type(default))):
                        raise ConfigError(f"config key {section.name}.{k} has the wrong type: {v!r}")
                    if isinstance(default, float) and isinstance(v, int):
                        v = float(v)
                    setattr(sub, k, v)
        return cfg.validate()

    @classmethod
    def from_toml(cls, path) -> "Config":
        with open(Path(path), "rb") as f:
            return cls.from_dict(tomllib.load(f))
