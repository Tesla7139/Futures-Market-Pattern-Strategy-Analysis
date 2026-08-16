"""
Pattern research: conditional forward-return event studies and their statistics.

METHODOLOGICAL NOTES
--------------------
1. The null hypothesis is NOT "the conditional mean forward return is zero".
   Equity indices drift upward, so almost any long-biased condition beats zero
   and a test against zero would manufacture significance out of drift. The
   null used here is:

       H0: E[ r_{t+1..t+h} | signal at t ] = E[ r_{t+1..t+h} ]

   i.e. the signal days are compared against ALL other days in the same
   sample. That isolates the information in the signal from the market's
   unconditional drift.

2. Overlapping forward returns are autocorrelated by construction: the 5-day
   forward returns on consecutive days share four days of data. Treating them
   as independent inflates t-statistics by roughly sqrt(h). Every t-statistic
   reported here therefore uses Newey-West (HAC) standard errors with a lag
   length of h, estimated via a dummy-variable regression

       r_fwd = a + b * 1{signal} + e

   where ``b`` is the conditional-vs-unconditional difference and its HAC
   t-statistic is the reported test statistic. A naive Welch t-statistic is
   also reported alongside so the size of the correction is visible.

3. Many hypotheses are tested. p-values are therefore additionally reported
   after a Benjamini-Hochberg false-discovery-rate adjustment across the whole
   grid of tests. An unadjusted p < 0.05 among ~60 tests is not evidence.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from scipy import stats

from . import config

with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    import statsmodels.api as sm


# --------------------------------------------------------------------------
# Forward returns (the dependent variable)
# --------------------------------------------------------------------------
def forward_return(close: pd.Series, horizon: int) -> pd.Series:
    """Return from the close of day t to the close of day t+horizon.

    This is the ONLY forward-looking transform in the project. It is the thing
    being predicted, never an input to a signal.
    """
    return (close.shift(-horizon) / close - 1.0).rename(f"fwd_{horizon}d")


def add_forward_returns(
    df: pd.DataFrame, horizons: list[int] = None
) -> pd.DataFrame:
    horizons = horizons or config.FORWARD_HORIZONS
    out = df.copy()
    for h in horizons:
        out[f"fwd_{h}d"] = forward_return(out["Close"], h)
    return out


# --------------------------------------------------------------------------
# Statistics
# --------------------------------------------------------------------------
def hac_difference_test(
    fwd: pd.Series, signal: pd.Series, hac_lags: int
) -> tuple[float, float, float]:
    """Regress forward return on a signal dummy with Newey-West errors.

    Returns ``(beta, t_stat, p_value)`` where beta is the difference between
    the conditional mean and the mean of all non-signal days.
    """
    frame = pd.concat([fwd.rename("y"), signal.astype(float).rename("d")], axis=1).dropna()
    if len(frame) < 20 or frame["d"].nunique() < 2:
        return np.nan, np.nan, np.nan

    X = sm.add_constant(frame[["d"]])
    model = sm.OLS(frame["y"], X).fit(
        cov_type="HAC", cov_kwds={"maxlags": max(int(hac_lags), 1)}
    )
    return float(model.params["d"]), float(model.tvalues["d"]), float(model.pvalues["d"])


def benjamini_hochberg(pvalues: pd.Series, alpha: float = 0.05) -> pd.DataFrame:
    """Benjamini-Hochberg FDR adjustment.

    Returns a frame with the adjusted p-values and a rejection flag. Used to
    ask honestly: of the effects that look significant, how many survive once
    we account for how many hypotheses we ran?
    """
    p = pvalues.dropna().sort_values()
    n = len(p)
    if n == 0:
        return pd.DataFrame(columns=["p_value", "p_adj", "reject"])

    ranks = np.arange(1, n + 1)
    adj = (p.values * n / ranks)
    # Enforce monotonicity from the largest p downwards.
    adj = np.minimum.accumulate(adj[::-1])[::-1]
    adj = np.clip(adj, 0, 1)

    out = pd.DataFrame({"p_value": p.values, "p_adj": adj, "reject": adj < alpha}, index=p.index)
    return out.reindex(pvalues.index)


def mean_ci(x: pd.Series, confidence: float = 0.95) -> tuple[float, float]:
    """Two-sided confidence interval for a mean (t distribution)."""
    x = x.dropna()
    n = len(x)
    if n < 3:
        return np.nan, np.nan
    se = x.std(ddof=1) / np.sqrt(n)
    lo, hi = stats.t.interval(confidence, n - 1, loc=x.mean(), scale=se)
    return float(lo), float(hi)


# --------------------------------------------------------------------------
# Event study
# --------------------------------------------------------------------------
def event_study(
    df: pd.DataFrame,
    signal: pd.Series,
    signal_name: str,
    horizons: list[int] = None,
    category: str = "",
) -> pd.DataFrame:
    """Compare forward returns on signal days against all other days.

    One row per (signal, horizon) with the descriptive statistics required by
    the brief plus the inferential statistics described in the module
    docstring.
    """
    horizons = horizons or config.FORWARD_HORIZONS
    signal = signal.reindex(df.index).fillna(False).astype(bool)
    rows = []

    for h in horizons:
        col = f"fwd_{h}d"
        fwd = df[col] if col in df.columns else forward_return(df["Close"], h)

        valid = fwd.notna()
        cond = fwd[valid & signal]
        base = fwd[valid & ~signal]
        uncond = fwd[valid]

        beta, t_hac, p_hac = hac_difference_test(fwd[valid], signal[valid], hac_lags=h)

        if len(cond) >= 3 and len(base) >= 3:
            t_welch, p_welch = stats.ttest_ind(cond, base, equal_var=False)
        else:
            t_welch, p_welch = np.nan, np.nan

        ci_lo, ci_hi = mean_ci(cond)

        rows.append(
            {
                "category": category,
                "signal": signal_name,
                "horizon_days": h,
                "n_signals": int(len(cond)),
                "n_baseline": int(len(base)),
                "signal_frequency": len(cond) / max(len(uncond), 1),
                "mean_fwd_ret": cond.mean() if len(cond) else np.nan,
                "median_fwd_ret": cond.median() if len(cond) else np.nan,
                "std_fwd_ret": cond.std(ddof=1) if len(cond) > 1 else np.nan,
                "pct_positive": (cond > 0).mean() if len(cond) else np.nan,
                "ci95_low": ci_lo,
                "ci95_high": ci_hi,
                "uncond_mean_fwd_ret": uncond.mean(),
                "uncond_pct_positive": (uncond > 0).mean(),
                "excess_vs_uncond": (cond.mean() - base.mean()) if len(cond) else np.nan,
                "t_stat_welch": t_welch,
                "p_value_welch": p_welch,
                "t_stat_hac": t_hac,
                "p_value_hac": p_hac,
            }
        )

    return pd.DataFrame(rows)


def run_event_studies(
    df: pd.DataFrame,
    signals: dict[str, tuple[str, pd.Series]],
    horizons: list[int] = None,
) -> pd.DataFrame:
    """Run ``event_study`` over a dict of ``name -> (category, mask)``."""
    frames = [
        event_study(df, mask, name, horizons=horizons, category=cat)
        for name, (cat, mask) in signals.items()
    ]
    out = pd.concat(frames, ignore_index=True)

    # Multiple-testing adjustment across the entire grid of tests.
    bh = benjamini_hochberg(out["p_value_hac"])
    out["p_value_hac_bh"] = bh["p_adj"].values
    out["significant_bh_5pct"] = bh["reject"].fillna(False).values
    out["interpretable"] = out["n_signals"] >= config.MIN_SIGNAL_OBS
    return out


# --------------------------------------------------------------------------
# Signal definitions
# --------------------------------------------------------------------------
def momentum_signals(df: pd.DataFrame) -> dict[str, tuple[str, pd.Series]]:
    """A. Momentum / continuation hypotheses.

    Hypothesis: recent price direction persists over a short horizon because
    information is incorporated gradually and trend-following flow reinforces
    the move.
    """
    sig: dict[str, tuple[str, pd.Series]] = {}
    for w in (3, 5, 10, 20):
        sig[f"mom_{w}d_positive"] = ("momentum", df[f"mom_{w}"] > 0)
        sig[f"mom_{w}d_top_quintile"] = (
            "momentum",
            df[f"mom_{w}"] > df[f"mom_{w}"].rolling(252, min_periods=126).quantile(0.80),
        )
    sig["breakout_20d_high"] = ("momentum", df["Close"] > df["high_20"])
    sig["breakout_55d_high"] = ("momentum", df["Close"] > df["high_55"])
    sig["breakdown_20d_low"] = ("momentum", df["Close"] < df["low_20"])
    sig["price_above_sma50"] = ("momentum", df["Close"] > df["sma_50"])
    sig["golden_cross_state"] = ("momentum", df["sma_50"] > df["sma_200"])
    sig["macd_above_signal"] = ("momentum", df["macd"] > df["macd_signal"])
    return sig


def mean_reversion_signals(df: pd.DataFrame) -> dict[str, tuple[str, pd.Series]]:
    """B. Short-term mean-reversion hypotheses.

    Hypothesis: sharp one-day moves partly reflect liquidity demand rather
    than information, so a fraction of the move is retraced once liquidity
    is replenished.
    """
    sig: dict[str, tuple[str, pd.Series]] = {}
    sig["ret_z20_below_-1.5"] = ("mean_reversion", df["ret_z_20"] < -1.5)
    sig["ret_z20_below_-2.0"] = ("mean_reversion", df["ret_z_20"] < -2.0)
    sig["ret_z20_above_+1.5"] = ("mean_reversion", df["ret_z_20"] > 1.5)
    sig["ret_z20_above_+2.0"] = ("mean_reversion", df["ret_z_20"] > 2.0)

    # Fixed-percentage thresholds, for readers who prefer an absolute rule.
    sig["daily_ret_below_-1pct"] = ("mean_reversion", df["ret"] < -0.01)
    sig["daily_ret_above_+1pct"] = ("mean_reversion", df["ret"] > 0.01)

    sig["close_2pct_below_sma20"] = ("mean_reversion", df["dist_sma_20"] < -0.02)
    sig["close_2pct_above_sma20"] = ("mean_reversion", df["dist_sma_20"] > 0.02)

    sig["rsi14_below_30"] = ("mean_reversion", df["rsi_14"] < 30)
    sig["rsi14_below_35"] = ("mean_reversion", df["rsi_14"] < 35)
    sig["rsi14_above_70"] = ("mean_reversion", df["rsi_14"] > 70)

    sig["below_lower_bollinger"] = ("mean_reversion", df["bb_pctb_20"] < 0.0)
    sig["above_upper_bollinger"] = ("mean_reversion", df["bb_pctb_20"] > 1.0)

    # Two consecutive down days: a weaker but far more frequent condition.
    sig["two_down_days"] = ("mean_reversion", (df["ret"] < 0) & (df["ret"].shift(1) < 0))
    sig["three_down_days"] = (
        "mean_reversion",
        (df["ret"] < 0) & (df["ret"].shift(1) < 0) & (df["ret"].shift(2) < 0),
    )
    return sig


def volume_signals(df: pd.DataFrame) -> dict[str, tuple[str, pd.Series]]:
    """C. Volume-conditioned hypotheses.

    Hypothesis: a move on unusually heavy volume reflects broad participation
    and genuine information, and should therefore continue; a move on light
    volume is more likely to be noise and should therefore reverse.
    """
    sig: dict[str, tuple[str, pd.Series]] = {}
    if "vol_ratio_20" not in df.columns:
        return sig

    vr = df["vol_ratio_20"]
    sig["volume_gt_1.5x_avg"] = ("volume", vr > 1.5)
    sig["volume_gt_2.0x_avg"] = ("volume", vr > 2.0)
    sig["volume_lt_0.7x_avg"] = ("volume", vr < 0.7)

    sig["high_volume_up_day"] = ("volume", (vr > 1.5) & (df["ret"] > 0))
    sig["high_volume_down_day"] = ("volume", (vr > 1.5) & (df["ret"] < 0))
    sig["low_volume_up_day"] = ("volume", (vr < 0.7) & (df["ret"] > 0))
    sig["low_volume_down_day"] = ("volume", (vr < 0.7) & (df["ret"] < 0))

    sig["breakout_20d_on_high_volume"] = (
        "volume",
        (df["Close"] > df["high_20"]) & (vr > 1.0),
    )
    sig["breakout_20d_on_low_volume"] = (
        "volume",
        (df["Close"] > df["high_20"]) & (vr <= 1.0),
    )
    return sig


def volatility_signals(df: pd.DataFrame) -> dict[str, tuple[str, pd.Series]]:
    """D. Volatility-conditioned hypotheses.

    Hypothesis: volatility is persistent and mean-reverting at different
    horizons. High-volatility states may carry a risk premium (higher
    subsequent return) or simply more noise; low-volatility states may precede
    expansion. This is tested rather than assumed.
    """
    sig: dict[str, tuple[str, pd.Series]] = {}
    pct = df["vol_pctile_252"]
    sig["vol20_top_tercile"] = ("volatility", pct > 2 / 3)
    sig["vol20_bottom_tercile"] = ("volatility", pct < 1 / 3)
    sig["vol20_top_decile"] = ("volatility", pct > 0.9)
    sig["vol20_bottom_decile"] = ("volatility", pct < 0.1)

    # Volatility spike: 20d vol jumps by more than 50% over 10 days.
    vol_change = df["vol_20d"] / df["vol_20d"].shift(10) - 1.0
    sig["vol_spike_50pct_10d"] = ("volatility", vol_change > 0.5)
    sig["vol_collapse_30pct_10d"] = ("volatility", vol_change < -0.3)

    sig["bollinger_squeeze"] = (
        "volatility",
        df["bb_width_20"] < df["bb_width_20"].rolling(252, min_periods=126).quantile(0.20),
    )
    return sig


def all_signals(df: pd.DataFrame) -> dict[str, tuple[str, pd.Series]]:
    sig = {}
    sig.update(momentum_signals(df))
    sig.update(mean_reversion_signals(df))
    sig.update(volume_signals(df))
    sig.update(volatility_signals(df))
    return sig


# --------------------------------------------------------------------------
# Volatility persistence
# --------------------------------------------------------------------------
def volatility_persistence(df: pd.DataFrame, max_lag: int = 20) -> pd.DataFrame:
    """Autocorrelation of |return| and of realised volatility.

    Tests the clustering hypothesis directly: if volatility is persistent,
    |r_t| should be strongly autocorrelated even though r_t is not.
    """
    absret = df["ret"].abs().dropna()
    ret = df["ret"].dropna()
    vol = df["vol_20d"].dropna()

    rows = []
    for lag in range(1, max_lag + 1):
        rows.append(
            {
                "lag": lag,
                "autocorr_return": ret.autocorr(lag),
                "autocorr_abs_return": absret.autocorr(lag),
                "autocorr_vol20d": vol.autocorr(lag),
            }
        )
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# Market regimes
# --------------------------------------------------------------------------
def trend_regime(df: pd.DataFrame, strength_window: int = 252) -> pd.Series:
    """Classify each day as Uptrend / Downtrend / Sideways.

    Definition (fully transparent, no fitted parameters):
      * direction  = sign(SMA50 - SMA200)
      * strength   = |SMA50 - SMA200| / Close
      * a day is "Sideways" when strength sits in the bottom third of its own
        TRAILING 252-day distribution, i.e. the two averages are close
        together relative to how far apart they usually are.
      * otherwise it is an Uptrend or Downtrend according to direction.

    The trailing percentile matters: using a full-sample percentile here would
    classify 2021 using the distribution of 2026, which is look-ahead.
    """
    gap = df["sma_50_200_gap"]
    strength = gap.abs()
    strength_rank = strength.rolling(strength_window, min_periods=strength_window // 2).rank(
        pct=True
    )

    regime = pd.Series("Sideways", index=df.index, dtype=object)
    regime[(strength_rank >= 1 / 3) & (gap > 0)] = "Uptrend"
    regime[(strength_rank >= 1 / 3) & (gap < 0)] = "Downtrend"
    regime[strength_rank.isna() | gap.isna()] = np.nan
    return regime.rename("trend_regime")


def volatility_regime(df: pd.DataFrame, window: int = 252) -> pd.Series:
    """Classify each day as Low / Medium / High volatility.

    Based on the TRAILING percentile rank of 20-day realised volatility within
    its own past ``window`` observations. Terciles: <1/3 Low, <2/3 Medium,
    else High.
    """
    pct = df["vol_pctile_252"] if "vol_pctile_252" in df.columns else None
    if pct is None:
        pct = df["vol_20d"].rolling(window, min_periods=window // 2).rank(pct=True)

    regime = pd.Series(np.nan, index=df.index, dtype=object)
    regime[pct < 1 / 3] = "Low"
    regime[(pct >= 1 / 3) & (pct < 2 / 3)] = "Medium"
    regime[pct >= 2 / 3] = "High"
    return regime.rename("vol_regime")


def add_regimes(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["trend_regime"] = trend_regime(out)
    out["vol_regime"] = volatility_regime(out)
    return out


def regime_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Days, share of sample and realised statistics for each regime."""
    rows = []
    for col in ("trend_regime", "vol_regime"):
        for label, grp in df.groupby(df[col], dropna=True):
            r = grp["ret"].dropna()
            rows.append(
                {
                    "regime_type": col,
                    "regime": label,
                    "days": len(grp),
                    "share_of_sample": len(grp) / len(df),
                    "mean_daily_ret": r.mean(),
                    "ann_return_in_regime": r.mean() * config.TRADING_DAYS_PER_YEAR,
                    "ann_vol_in_regime": r.std(ddof=1)
                    * np.sqrt(config.TRADING_DAYS_PER_YEAR),
                    "pct_positive_days": (r > 0).mean(),
                }
            )
    return pd.DataFrame(rows)
