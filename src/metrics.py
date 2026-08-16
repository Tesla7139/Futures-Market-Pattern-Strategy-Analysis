"""
Performance and risk metrics.

Every metric is computed from a realised return series or a trade list. No
metric is ever hard-coded, and no metric is stored between runs: the numbers in
``results/`` are regenerated from the data on every execution.

Conventions
-----------
* Annualisation uses 252 trading days.
* Annualised return is a CAGR (geometric), not an arithmetic mean scaled up.
  The arithmetic version flatters volatile strategies.
* Sharpe uses a zero risk-free rate (see ``config.RISK_FREE_RATE`` for why,
  and the limitations section for what that does to the interpretation).
* Sharpe is computed from daily returns as
  ``mean / std * sqrt(252)``, which assumes serial independence. Strategies
  with a multi-day holding period violate that mildly; the block-bootstrap
  confidence interval in ``sharpe_bootstrap_ci`` is the honest counterweight.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import config

TD = config.TRADING_DAYS_PER_YEAR


# --------------------------------------------------------------------------
# Return-series metrics
# --------------------------------------------------------------------------
def total_return(returns: pd.Series) -> float:
    r = returns.dropna()
    return float((1.0 + r).prod() - 1.0) if len(r) else np.nan


def annualised_return(returns: pd.Series) -> float:
    """Geometric annualised return (CAGR) over the realised number of days."""
    r = returns.dropna()
    n = len(r)
    if n == 0:
        return np.nan
    growth = float((1.0 + r).prod())
    if growth <= 0:
        return -1.0
    return float(growth ** (TD / n) - 1.0)


def annualised_volatility(returns: pd.Series) -> float:
    r = returns.dropna()
    return float(r.std(ddof=1) * np.sqrt(TD)) if len(r) > 1 else np.nan


def sharpe_ratio(returns: pd.Series, risk_free: float = None) -> float:
    risk_free = config.RISK_FREE_RATE if risk_free is None else risk_free
    r = returns.dropna()
    if len(r) < 2:
        return np.nan
    excess = r - risk_free / TD
    sd = excess.std(ddof=1)
    if sd == 0 or np.isnan(sd):
        return np.nan
    return float(excess.mean() / sd * np.sqrt(TD))


def sortino_ratio(returns: pd.Series, risk_free: float = None) -> float:
    risk_free = config.RISK_FREE_RATE if risk_free is None else risk_free
    r = returns.dropna()
    if len(r) < 2:
        return np.nan
    excess = r - risk_free / TD
    downside = excess[excess < 0]
    dd = downside.std(ddof=1)
    if len(downside) < 2 or dd == 0 or np.isnan(dd):
        return np.nan
    return float(excess.mean() / dd * np.sqrt(TD))


def max_drawdown(returns: pd.Series) -> float:
    """Worst peak-to-trough decline of the compounded equity curve (negative)."""
    r = returns.dropna()
    if len(r) == 0:
        return np.nan
    equity = (1.0 + r).cumprod()
    return float((equity / equity.cummax() - 1.0).min())


def max_drawdown_duration(returns: pd.Series) -> int:
    """Longest run of consecutive days spent below a prior equity peak."""
    r = returns.dropna()
    if len(r) == 0:
        return 0
    equity = (1.0 + r).cumprod()
    underwater = equity < equity.cummax()
    if not underwater.any():
        return 0
    grp = (~underwater).cumsum()
    return int(underwater.groupby(grp).sum().max())


def calmar_ratio(returns: pd.Series) -> float:
    mdd = max_drawdown(returns)
    if mdd is None or np.isnan(mdd) or mdd == 0:
        return np.nan
    return float(annualised_return(returns) / abs(mdd))


def hit_rate_daily(returns: pd.Series) -> float:
    """Share of ACTIVE days that were positive (flat days are excluded)."""
    r = returns.dropna()
    active = r[r != 0]
    return float((active > 0).mean()) if len(active) else np.nan


def skew_kurt(returns: pd.Series) -> tuple[float, float]:
    r = returns.dropna()
    if len(r) < 4:
        return np.nan, np.nan
    return float(r.skew()), float(r.kurtosis())


def value_at_risk(returns: pd.Series, level: float = 0.05) -> float:
    """Historical daily VaR at ``level`` (returned as a negative number)."""
    r = returns.dropna()
    return float(np.quantile(r, level)) if len(r) else np.nan


def expected_shortfall(returns: pd.Series, level: float = 0.05) -> float:
    r = returns.dropna()
    if len(r) == 0:
        return np.nan
    var = np.quantile(r, level)
    tail = r[r <= var]
    return float(tail.mean()) if len(tail) else np.nan


# --------------------------------------------------------------------------
# Trade-level metrics
# --------------------------------------------------------------------------
def trade_metrics(trades: pd.DataFrame) -> dict:
    """Summarise a trade list produced by ``backtest.extract_trades``."""
    if trades is None or len(trades) == 0:
        return {
            "n_trades": 0,
            "win_rate": np.nan,
            "profit_factor": np.nan,
            "avg_trade_return": np.nan,
            "median_trade_return": np.nan,
            "best_trade": np.nan,
            "worst_trade": np.nan,
            "avg_holding_days": np.nan,
            "avg_win": np.nan,
            "avg_loss": np.nan,
        }

    r = trades["net_return"]
    wins, losses = r[r > 0], r[r < 0]
    gross_profit = float(wins.sum())
    gross_loss = float(-losses.sum())

    return {
        "n_trades": int(len(trades)),
        "win_rate": float((r > 0).mean()),
        "profit_factor": float(gross_profit / gross_loss) if gross_loss > 0 else np.inf,
        "avg_trade_return": float(r.mean()),
        "median_trade_return": float(r.median()),
        "best_trade": float(r.max()),
        "worst_trade": float(r.min()),
        "avg_holding_days": float(trades["holding_days"].mean()),
        "avg_win": float(wins.mean()) if len(wins) else np.nan,
        "avg_loss": float(losses.mean()) if len(losses) else np.nan,
    }


# --------------------------------------------------------------------------
# Robustness of the Sharpe estimate
# --------------------------------------------------------------------------
def sharpe_bootstrap_ci(
    returns: pd.Series,
    block: int = 20,
    n_boot: int = 2000,
    confidence: float = 0.95,
    seed: int = None,
) -> tuple[float, float]:
    """Stationary block-bootstrap confidence interval for the Sharpe ratio.

    Resampling in BLOCKS (not individual days) preserves the serial
    dependence and volatility clustering of the return series, which an
    i.i.d. bootstrap would destroy. This answers "how precisely is this Sharpe
    even estimated?", which for a ~4-year sample is usually the most important
    caveat on any reported Sharpe.
    """
    r = returns.dropna().values
    n = len(r)
    if n < block * 3:
        return np.nan, np.nan

    rng = np.random.default_rng(config.RANDOM_SEED if seed is None else seed)
    n_blocks = int(np.ceil(n / block))
    starts = rng.integers(0, n - block, size=(n_boot, n_blocks))
    offsets = np.arange(block)
    idx = (starts[:, :, None] + offsets[None, None, :]).reshape(n_boot, -1)[:, :n]

    samples = r[idx]
    mu = samples.mean(axis=1)
    sd = samples.std(axis=1, ddof=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        sharpes = np.where(sd > 0, mu / sd * np.sqrt(TD), np.nan)

    lo = float(np.nanquantile(sharpes, (1 - confidence) / 2))
    hi = float(np.nanquantile(sharpes, 1 - (1 - confidence) / 2))
    return lo, hi


# --------------------------------------------------------------------------
# Full summary
# --------------------------------------------------------------------------
def summarise(
    returns: pd.Series,
    trades: pd.DataFrame = None,
    name: str = "strategy",
    exposure: pd.Series = None,
    bootstrap: bool = False,
) -> dict:
    """Assemble the complete metric set required by the brief."""
    r = returns.dropna()

    out = {
        "strategy": name,
        "start": r.index.min().date() if len(r) else None,
        "end": r.index.max().date() if len(r) else None,
        "n_days": int(len(r)),
        "years": round(len(r) / TD, 2),
        "total_return": total_return(r),
        "ann_return": annualised_return(r),
        "ann_volatility": annualised_volatility(r),
        "sharpe": sharpe_ratio(r),
        "sortino": sortino_ratio(r),
        "max_drawdown": max_drawdown(r),
        "max_dd_duration_days": max_drawdown_duration(r),
        "calmar": calmar_ratio(r),
        "daily_hit_rate": hit_rate_daily(r),
        "var_95_daily": value_at_risk(r, 0.05),
        "expected_shortfall_95_daily": expected_shortfall(r, 0.05),
    }
    out["skew"], out["excess_kurtosis"] = skew_kurt(r)

    if exposure is not None:
        e = exposure.reindex(r.index).fillna(0.0)
        out["time_in_market"] = float((e.abs() > 0).mean())
        out["avg_gross_exposure"] = float(e.abs().mean())
    else:
        out["time_in_market"] = np.nan
        out["avg_gross_exposure"] = np.nan

    out.update(trade_metrics(trades))

    if bootstrap:
        lo, hi = sharpe_bootstrap_ci(r)
        out["sharpe_ci95_low"] = lo
        out["sharpe_ci95_high"] = hi

    return out


def summary_frame(summaries: list[dict]) -> pd.DataFrame:
    return pd.DataFrame(summaries)


# --------------------------------------------------------------------------
# Presentation helpers
# --------------------------------------------------------------------------
PCT_COLS = {
    "total_return", "ann_return", "ann_volatility", "max_drawdown",
    "daily_hit_rate", "win_rate", "avg_trade_return", "median_trade_return",
    "best_trade", "worst_trade", "avg_win", "avg_loss", "time_in_market",
    "avg_gross_exposure", "var_95_daily", "expected_shortfall_95_daily",
}
RATIO_COLS = {
    "sharpe", "sortino", "calmar", "profit_factor",
    "sharpe_ci95_low", "sharpe_ci95_high", "skew", "excess_kurtosis",
}


def format_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Human-readable copy of a metric table (percentages and 2dp ratios)."""
    out = df.copy()
    for c in out.columns:
        if c in PCT_COLS:
            out[c] = out[c].map(lambda v: "" if pd.isna(v) else f"{v:.2%}")
        elif c in RATIO_COLS:
            out[c] = out[c].map(
                lambda v: "" if pd.isna(v) else ("inf" if np.isinf(v) else f"{v:.2f}")
            )
        elif c == "avg_holding_days":
            out[c] = out[c].map(lambda v: "" if pd.isna(v) else f"{v:.1f}")
    return out
