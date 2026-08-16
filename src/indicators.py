"""
Technical indicators and basic return/risk transforms.

LOOK-AHEAD POLICY (applies to every function in this module)
-----------------------------------------------------------
Every value returned for date ``t`` is computed using data from dates
``<= t`` only. All rolling windows are backward-looking and right-aligned,
which is the pandas default for ``.rolling()``. Nothing here uses
``center=True``, and nothing uses a future-looking shift.

The one place a forward shift is legitimate is ``forward_return`` in
``patterns.py``, which deliberately looks ahead because it is the *dependent*
variable of the research, never an input to a signal.

Each indicator carries the economic hypothesis it is meant to express, so that
no indicator ends up in a strategy just because it exists.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import config


# --------------------------------------------------------------------------
# Returns
# --------------------------------------------------------------------------
def daily_returns(close: pd.Series, log: bool = False) -> pd.Series:
    """Simple (or log) close-to-close daily returns."""
    if log:
        return np.log(close / close.shift(1)).rename("log_return")
    return close.pct_change().rename("daily_return")


def periodic_returns(close: pd.Series, rule: str) -> pd.Series:
    """Resampled period returns, e.g. rule='W-FRI' or 'ME'.

    Uses the last observed close in each period, so no partial-period value is
    invented.
    """
    period_close = close.resample(rule).last().dropna()
    return period_close.pct_change().dropna()


def cumulative_return(returns: pd.Series) -> pd.Series:
    """Compounded growth of 1 unit of capital."""
    return (1.0 + returns.fillna(0.0)).cumprod()


# --------------------------------------------------------------------------
# Volatility
# --------------------------------------------------------------------------
def rolling_volatility(
    returns: pd.Series, window: int, annualise: bool = True
) -> pd.Series:
    """Trailing standard deviation of returns over ``window`` days.

    Hypothesis: volatility is persistent (it clusters), so the trailing
    realised standard deviation is an informative estimate of near-term risk.
    """
    vol = returns.rolling(window, min_periods=window).std(ddof=1)
    if annualise:
        vol = vol * np.sqrt(config.TRADING_DAYS_PER_YEAR)
    return vol.rename(f"vol_{window}d")


def rolling_percentile(series: pd.Series, window: int = 252) -> pd.Series:
    """Percentile rank of today's value within the trailing ``window`` values.

    Critically this is a TRAILING rank, not a full-sample rank. A full-sample
    percentile would leak the future distribution into a past classification,
    which is a classic and easy-to-miss look-ahead bug in regime work.
    """
    return series.rolling(window, min_periods=window // 2).rank(pct=True)


# --------------------------------------------------------------------------
# Moving averages
# --------------------------------------------------------------------------
def sma(series: pd.Series, window: int) -> pd.Series:
    """Simple moving average.

    Hypothesis: a slow average approximates the prevailing price level, so the
    gap between price and its average measures short-term displacement.
    """
    return series.rolling(window, min_periods=window).mean().rename(f"sma_{window}")


def ema(series: pd.Series, span: int) -> pd.Series:
    """Exponential moving average.

    Hypothesis: as SMA, but weighting recent prices more heavily, which
    responds faster to a genuine change in level at the cost of more noise.
    """
    return series.ewm(span=span, adjust=False, min_periods=span).mean().rename(f"ema_{span}")


# --------------------------------------------------------------------------
# Oscillators
# --------------------------------------------------------------------------
def rsi(close: pd.Series, window: int = 14) -> pd.Series:
    """Wilder's Relative Strength Index.

    Hypothesis: RSI compresses recent up-move magnitude relative to total
    move magnitude into 0-100. Extreme readings identify moves that are large
    relative to their own recent history, which is the natural condition under
    which to test short-term mean reversion.

    Uses Wilder's smoothing (alpha = 1/window), not a simple average.
    """
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)

    avg_gain = gain.ewm(alpha=1 / window, adjust=False, min_periods=window).mean()
    avg_loss = loss.ewm(alpha=1 / window, adjust=False, min_periods=window).mean()

    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    out = 100.0 - (100.0 / (1.0 + rs))
    # A window with no down-days is RSI 100 by definition.
    out = out.where(avg_loss.notna() & (avg_loss != 0), 100.0).where(avg_gain.notna())
    return out.rename(f"rsi_{window}")


def macd(
    close: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9
) -> pd.DataFrame:
    """MACD line, signal line and histogram.

    Hypothesis: the difference between a fast and a slow EMA is a
    scale-free measure of whether the recent price path is accelerating
    upward or downward, i.e. a trend-strength proxy.
    """
    ema_fast = close.ewm(span=fast, adjust=False, min_periods=fast).mean()
    ema_slow = close.ewm(span=slow, adjust=False, min_periods=slow).mean()
    line = ema_fast - ema_slow
    sig = line.ewm(span=signal, adjust=False, min_periods=signal).mean()
    return pd.DataFrame(
        {"macd": line, "macd_signal": sig, "macd_hist": line - sig}
    )


# --------------------------------------------------------------------------
# Range / volatility bands
# --------------------------------------------------------------------------
def true_range(high: pd.Series, low: pd.Series, close: pd.Series) -> pd.Series:
    """Max of today's range and the gap-adjusted ranges vs yesterday's close."""
    prev_close = close.shift(1)
    tr = pd.concat(
        [(high - low), (high - prev_close).abs(), (low - prev_close).abs()], axis=1
    ).max(axis=1)
    return tr.rename("true_range")


def atr(high: pd.Series, low: pd.Series, close: pd.Series, window: int = 14) -> pd.Series:
    """Average True Range (Wilder smoothing).

    Hypothesis: ATR measures the typical daily excursion including overnight
    gaps, so it is the natural unit in which to size a stop or normalise a
    move. Used here for stop distance, not for direction.
    """
    tr = true_range(high, low, close)
    return tr.ewm(alpha=1 / window, adjust=False, min_periods=window).mean().rename(
        f"atr_{window}"
    )


def bollinger_bands(
    close: pd.Series, window: int = 20, n_std: float = 2.0
) -> pd.DataFrame:
    """Bollinger Bands and the %B position within them.

    Hypothesis: expressing displacement from the moving average in units of
    that window's own standard deviation makes "far from average" comparable
    across calm and turbulent periods. A fixed percentage threshold would not
    be.
    """
    mid = close.rolling(window, min_periods=window).mean()
    sd = close.rolling(window, min_periods=window).std(ddof=1)
    upper = mid + n_std * sd
    lower = mid - n_std * sd
    width = (upper - lower) / mid
    pct_b = (close - lower) / (upper - lower)
    return pd.DataFrame(
        {
            f"bb_mid_{window}": mid,
            f"bb_upper_{window}": upper,
            f"bb_lower_{window}": lower,
            f"bb_width_{window}": width,
            f"bb_pctb_{window}": pct_b,
        }
    )


# --------------------------------------------------------------------------
# Drawdown
# --------------------------------------------------------------------------
def drawdown_series(equity: pd.Series) -> pd.DataFrame:
    """Running peak, drawdown and underwater duration of an equity curve."""
    running_max = equity.cummax()
    dd = equity / running_max - 1.0
    underwater = (dd < 0).astype(int)
    # Consecutive-days-underwater counter.
    grp = (underwater == 0).cumsum()
    days_uw = underwater.groupby(grp).cumsum()
    return pd.DataFrame(
        {"running_max": running_max, "drawdown": dd, "days_underwater": days_uw}
    )


# --------------------------------------------------------------------------
# Volume
# --------------------------------------------------------------------------
def volume_ratio(volume: pd.Series, window: int = 20) -> pd.Series:
    """Volume relative to its own trailing average.

    Hypothesis: absolute volume trends over time (and differs across
    instruments), so only *relative* volume is comparable through the sample.
    The trailing average excludes today to avoid the ratio being mechanically
    dampened by its own denominator.
    """
    avg = volume.shift(1).rolling(window, min_periods=window // 2).mean()
    return (volume / avg).rename(f"vol_ratio_{window}")


def zscore(series: pd.Series, window: int) -> pd.Series:
    """Trailing z-score of a series against its own rolling distribution."""
    mu = series.rolling(window, min_periods=window).mean()
    sd = series.rolling(window, min_periods=window).std(ddof=1)
    return ((series - mu) / sd).rename(f"z_{window}")


# --------------------------------------------------------------------------
# Assemble the full feature frame
# --------------------------------------------------------------------------
def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Attach every indicator used anywhere in the project to a clean OHLCV frame.

    All columns are strictly backward-looking as of their own date.
    """
    out = df.copy()
    close, high, low = out["Close"], out["High"], out["Low"]

    # Returns and volatility
    out["ret"] = daily_returns(close)
    out["log_ret"] = daily_returns(close, log=True)
    for w in (10, 20, 60):
        out[f"vol_{w}d"] = rolling_volatility(out["ret"], w)
    out["vol_pctile_252"] = rolling_percentile(out["vol_20d"], 252)

    # Moving averages
    for w in (10, 20, 50, 200):
        out[f"sma_{w}"] = sma(close, w)
    for s in (12, 20, 26):
        out[f"ema_{s}"] = ema(close, s)

    # Distance from average, in percent and in volatility units
    for w in (10, 20, 50):
        out[f"dist_sma_{w}"] = close / out[f"sma_{w}"] - 1.0

    # Momentum (trailing, i.e. return OVER the past n days as of today)
    for w in (3, 5, 10, 20):
        out[f"mom_{w}"] = close.pct_change(w)

    # Rolling extremes. shift(1) makes these the highest/lowest close of the
    # PRIOR w days, so that "close > 20-day high" is a genuine new extreme and
    # not trivially comparing today's close with itself.
    for w in (20, 55):
        out[f"high_{w}"] = close.shift(1).rolling(w, min_periods=w).max()
        out[f"low_{w}"] = close.shift(1).rolling(w, min_periods=w).min()

    # Oscillators
    out["rsi_14"] = rsi(close, 14)
    out = out.join(macd(close))

    # Range / bands
    out["atr_14"] = atr(high, low, close, 14)
    out["atr_pct"] = out["atr_14"] / close
    out = out.join(bollinger_bands(close, 20, 2.0))

    # Return z-score (how extreme is today's move vs its recent distribution)
    out["ret_z_20"] = zscore(out["ret"], 20)
    out["ret_z_60"] = zscore(out["ret"], 60)

    # Volume
    if "Volume" in out.columns:
        out["vol_ratio_20"] = volume_ratio(out["Volume"], 20)
        out["volume_sma_20"] = out["Volume"].shift(1).rolling(20, min_periods=10).mean()

    # Trend structure
    out["sma_50_200_gap"] = (out["sma_50"] - out["sma_200"]) / close
    out["trend_strength"] = out["sma_50_200_gap"].abs()

    return out
