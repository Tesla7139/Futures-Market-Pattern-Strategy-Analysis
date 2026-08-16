"""
Rule-based strategies.

HOW THESE WERE CHOSEN
---------------------
Every threshold below was read off the IN-SAMPLE event-study table
(notebook 03, ``results/pattern_results.csv``), which covers 2021-01-01 to
2025-03-18 only. The out-of-sample block was not looked at, in any form,
before these rules were frozen. No parameter was tuned by running a backtest
and adjusting until the equity curve improved.

Where the in-sample research contradicted the "obvious" rule, the research
won and the disagreement is documented in the strategy's docstring. The
clearest example is Strategy 1: the textbook rule is "breakout confirmed by
heavy volume", but in this sample volume-confirmed breakouts performed WORSE
than unconfirmed ones, so the volume filter was left out and is instead
reported in the sensitivity table.

POSITION CONVENTION
-------------------
Each function returns a ``target`` series: the desired exposure as of that
day's close, in units of notional (1.0 = fully long, 0.0 = flat). The
one-day execution shift that prevents look-ahead is applied by
``backtest.run_backtest``, never here.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------
# Frozen parameters
# --------------------------------------------------------------------------
# Each entry records the in-sample statistic that justifies the value, so a
# reader can check the parameter against the evidence rather than trusting it.
PARAMS = {
    "momentum": {
        # 20-day breakout: strongest (though statistically weak) momentum
        # signal in-sample. 1-day excess +0.093% (HAC t=1.50, p=0.13);
        # 10-day excess +0.202% (t=0.57). 55-day breakout was worse.
        "lookback": 20,
        # 10 days: the horizon at which momentum excess was least bad.
        # mom_20d top-quintile 10-day excess +0.72% (t=1.46).
        "max_hold": 10,
        # Trend-break exit. Not researched as a signal in its own right; it is
        # a risk control, and its effect is reported in the sensitivity table.
        "exit_below_sma": 20,
    },
    "mean_reversion": {
        # Close at least 2% below its own 20-day average. n=127 in-sample.
        # 1-day excess +0.329% (HAC t=2.85, p=0.004)
        # 3-day excess +0.612% (HAC t=2.58, p=0.010)
        # 5-day excess +0.525% (HAC t=1.96, p=0.050)
        "displacement": -0.02,
        "sma_window": 20,
        # RSI confirmation. The tested threshold was 35 (5-day excess +0.81%,
        # t=2.76). We use a deliberately LOOSER 40 here: tightening towards
        # the more "significant" RSI<30 bucket would cut the sample to n=13,
        # which is exactly the kind of small-sample artefact this project is
        # trying not to fall for. RSI sensitivity is reported.
        "rsi_max": 40,
        # 3 days: excess return per day peaks at the short end and decays
        # (0.33%/day at h=1, 0.20%/day at h=3, 0.10%/day at h=5), so the
        # shortest horizon that comfortably covers costs is chosen.
        "max_hold": 3,
    },
    "volume_rebound": {
        # Volume > 1.5x its trailing 20-day average. n=51 in-sample.
        # 10-day excess +1.736% (HAC t=3.38, p=0.0007) - the ONLY signal in
        # the 164-test grid that survives a Benjamini-Hochberg FDR correction
        # (adjusted p=0.032).
        # The effect is direction-independent: high-volume UP days and
        # high-volume DOWN days both show ~+2.1% mean 10-day forward return,
        # so the rule does not condition on the sign of the move.
        "volume_multiple": 1.5,
        "volume_window": 20,
        "max_hold": 10,
    },
    "regime": {
        # Trend/vol regimes are defined in patterns.py from trailing
        # percentiles only. No parameter here was fitted.
        "trend_col": "trend_regime",
        "vol_col": "vol_regime",
    },
}


# --------------------------------------------------------------------------
# Position construction helper
# --------------------------------------------------------------------------
def hold_positions(
    entry: pd.Series,
    max_hold: int,
    exit_signal: pd.Series = None,
    reset_on_reentry: bool = True,
) -> pd.Series:
    """Turn discrete entry events into a continuous target-exposure series.

    Semantics
    ---------
    * An entry event while flat opens a position on that day's close.
    * The position is closed after ``max_hold`` days, or earlier if
      ``exit_signal`` is True on a day the position is open.
    * ``reset_on_reentry``: if the entry condition fires again while the
      position is already open, the holding clock restarts. This means a
      persistently-true condition keeps the position open, which is the
      intended behaviour for a trend signal and avoids the artificial
      churn of exiting and immediately re-entering (which would also
      manufacture fake trades and fake costs).

    All decisions use only the current row, so the output for day t depends
    only on information available at the close of day t.
    """
    entry = entry.fillna(False).astype(bool)
    if exit_signal is None:
        exit_signal = pd.Series(False, index=entry.index)
    exit_signal = exit_signal.reindex(entry.index).fillna(False).astype(bool)

    target = np.zeros(len(entry), dtype=float)
    days_left = 0

    e = entry.values
    x = exit_signal.values

    for i in range(len(entry)):
        # 1. An exit condition seen at THIS close flattens the target for this
        #    close, so no exposure is carried into the next day. Exits are
        #    evaluated before entries so that both act on the same
        #    information set as the entry rule - an exit that were applied
        #    after the target was written would take effect a day late, which
        #    is a subtle way of letting the strategy hold through a signal it
        #    had already seen.
        if days_left > 0 and x[i]:
            days_left = 0

        # 2. A fresh entry (re)starts the holding clock.
        if e[i] and (days_left == 0 or reset_on_reentry):
            days_left = max_hold

        # 3. Write the target and consume one day of the clock.
        if days_left > 0:
            target[i] = 1.0
            days_left -= 1

    return pd.Series(target, index=entry.index, name="target")


# --------------------------------------------------------------------------
# Strategy 1 - Momentum breakout
# --------------------------------------------------------------------------
def strategy_momentum(
    df: pd.DataFrame,
    lookback: int = None,
    max_hold: int = None,
    exit_below_sma: int = None,
    require_volume: bool = False,
    volume_multiple: float = 1.0,
) -> pd.Series:
    """Strategy 1: 20-day breakout, long/flat.

    HYPOTHESIS
        Information is incorporated into price gradually, and trend-following
        flow reinforces a move, so a close at a new 20-day high should be
        followed by above-average returns.

    RULES
        Entry : Close > highest close of the PRIOR ``lookback`` days.
        Exit  : after ``max_hold`` days, or if Close falls below its 20-day SMA.
        Side  : long or flat. No shorts - the in-sample downside breakdown
                signal (``breakdown_20d_low``) had a POSITIVE forward excess
                return (+0.54% over 5 days, t=2.14), i.e. shorting breakdowns
                would have lost money in this sample.

    IN-SAMPLE VERDICT (recorded before running the backtest)
        The evidence for this hypothesis is weak. No momentum signal reached
        |HAC t| > 1.6 at any horizon, and the volume-confirmed breakout was
        WORSE than the plain breakout (5-day excess -0.17% vs -0.00%). The
        strategy is retained because a pre-registered prediction that turns
        out badly is a result, not a failure - and because it is the natural
        control for the mean-reversion findings.

    ``require_volume`` reproduces the textbook "breakout on heavy volume"
    variant so the sensitivity table can show why it was rejected.
    """
    p = PARAMS["momentum"]
    lookback = p["lookback"] if lookback is None else lookback
    max_hold = p["max_hold"] if max_hold is None else max_hold
    exit_below_sma = p["exit_below_sma"] if exit_below_sma is None else exit_below_sma

    high_col = f"high_{lookback}"
    prior_high = (
        df[high_col]
        if high_col in df.columns
        else df["Close"].shift(1).rolling(lookback, min_periods=lookback).max()
    )

    entry = df["Close"] > prior_high

    if require_volume:
        vr = df.get("vol_ratio_20")
        if vr is not None:
            # NaN volume (a cleaned zero-print) must not count as confirmation.
            entry = entry & (vr > volume_multiple).fillna(False)

    sma_col = f"sma_{exit_below_sma}"
    sma = (
        df[sma_col]
        if sma_col in df.columns
        else df["Close"].rolling(exit_below_sma, min_periods=exit_below_sma).mean()
    )
    exit_signal = df["Close"] < sma

    return hold_positions(entry, max_hold, exit_signal).rename("S1_momentum")


# --------------------------------------------------------------------------
# Strategy 2 - Mean reversion
# --------------------------------------------------------------------------
def strategy_mean_reversion(
    df: pd.DataFrame,
    displacement: float = None,
    sma_window: int = None,
    rsi_max: float = None,
    max_hold: int = None,
) -> pd.Series:
    """Strategy 2: buy short-term downside displacement, long/flat.

    HYPOTHESIS
        A sharp fall below the recent average price partly reflects liquidity
        demand (forced or impatient selling) rather than new information, so
        part of the move is retraced once liquidity is replenished.

    RULES
        Entry : Close <= SMA20 * (1 + displacement), i.e. at least 2% below
                the 20-day average          [in-sample n=127]
                AND RSI(14) < 40             [confirmation]
        Exit  : after ``max_hold`` = 3 days, or earlier if Close recovers back
                above its 20-day SMA (the displacement that motivated the
                trade has closed).
        Side  : long or flat.

    WHY NOT SYMMETRIC?
        The upside mirror image does not exist in this sample. Close >2% ABOVE
        SMA20 gave a 1-day excess of only +0.046% (t=0.78) and RSI>70 gave
        -0.33% over 5 days (t=-1.19). Neither is significant, so no short leg
        was added. The effect is asymmetric, and the strategy reflects that
        rather than imposing symmetry for elegance.

    A DELIBERATE OMISSION
        "Two consecutive down days" and "three consecutive down days" both
        predicted BELOW-average next-day returns (t=-2.21 and t=-2.66), i.e.
        short-term weakness continues. So this strategy conditions on the
        SIZE of the displacement, not on a streak of down days - those are
        different and partly opposing effects.
    """
    p = PARAMS["mean_reversion"]
    displacement = p["displacement"] if displacement is None else displacement
    sma_window = p["sma_window"] if sma_window is None else sma_window
    rsi_max = p["rsi_max"] if rsi_max is None else rsi_max
    max_hold = p["max_hold"] if max_hold is None else max_hold

    sma_col = f"sma_{sma_window}"
    sma = (
        df[sma_col]
        if sma_col in df.columns
        else df["Close"].rolling(sma_window, min_periods=sma_window).mean()
    )
    dist = df["Close"] / sma - 1.0

    entry = dist <= displacement
    if rsi_max is not None:
        entry = entry & (df["rsi_14"] < rsi_max)

    exit_signal = df["Close"] > sma

    return hold_positions(entry, max_hold, exit_signal).rename("S2_mean_reversion")


# --------------------------------------------------------------------------
# Strategy 3 - Regime-aware switch
# --------------------------------------------------------------------------
def strategy_regime_aware(
    df: pd.DataFrame,
    momentum_kwargs: dict = None,
    mean_reversion_kwargs: dict = None,
) -> pd.Series:
    """Strategy 3: run momentum in trends, mean reversion otherwise.

    HYPOTHESIS
        The two effects above are not competing descriptions of the same
        market - they operate in different states. Continuation should be more
        likely when the market has an established direction; displacement
        should revert when it does not.

    RULES
        Regime is taken from ``patterns.trend_regime``:
            Uptrend                -> follow Strategy 1's momentum rules
            Sideways or Downtrend  -> follow Strategy 2's mean-reversion rules
        The regime label used on day t is computed from data up to day t only
        (it is built from trailing 252-day percentile ranks of the SMA50-SMA200
        gap), so this switch introduces no look-ahead.

        Days with no regime label (the first ~year, before SMA200 and the
        trailing percentile window are populated) are flat.

    NOTE ON HONESTY
        This strategy has more moving parts than the other two and is
        therefore the most exposed to overfitting, even though none of its
        parameters were fitted. Its out-of-sample result should be read with
        that in mind.
    """
    mom = strategy_momentum(df, **(momentum_kwargs or {}))
    mrv = strategy_mean_reversion(df, **(mean_reversion_kwargs or {}))

    regime = df.get(PARAMS["regime"]["trend_col"])
    if regime is None:
        raise KeyError(
            "strategy_regime_aware requires a 'trend_regime' column; "
            "call patterns.add_regimes(df) first."
        )

    is_uptrend = regime.eq("Uptrend")
    is_other = regime.isin(["Sideways", "Downtrend"])

    target = pd.Series(0.0, index=df.index)
    target[is_uptrend] = mom[is_uptrend]
    target[is_other] = mrv[is_other]
    return target.rename("S3_regime_aware")


# --------------------------------------------------------------------------
# Strategy 4 - Volume-spike rebound
# --------------------------------------------------------------------------
def strategy_volume_rebound(
    df: pd.DataFrame,
    volume_multiple: float = None,
    volume_window: int = 20,
    max_hold: int = None,
) -> pd.Series:
    """Strategy 4: long after an unusually heavy-volume day.

    This is the direct implementation of the single strongest finding in the
    in-sample research, and the only one that survives a multiple-testing
    correction across the whole 164-test grid.

    HYPOTHESIS
        A day of unusually heavy participation marks a point of elevated
        uncertainty and risk transfer. Compensation for absorbing that risk
        shows up as above-average returns over the following two weeks. Note
        this is a RISK-PREMIUM story, not a directional-information story -
        which is exactly why the rule ignores the sign of the move.

    EVIDENCE (in-sample, 2021-01-01 to 2025-03-18)
        Volume > 1.5x its trailing 20-day average, n=51 days:
            10-day mean forward return  +2.162%  vs unconditional +0.511%
            excess +1.736%, HAC t=3.38, p=0.0007, BH-adjusted p=0.032
            84.3% of signals had a positive 10-day forward return
        High-volume UP days   (n=21): 10-day mean +2.185%
        High-volume DOWN days (n=30): 10-day mean +2.146%
        -> essentially identical, so the signal is about participation, not
           direction.

    RULES
        Entry : Volume > 1.5 x trailing 20-day average volume.
        Exit  : after 10 days. No early exit - the evidence is about a
                fixed 10-day forward window, so imposing an unresearched
                exit rule would not be supported by anything.
        Side  : long or flat.

    THE CAVEAT THAT MATTERS
        51 signal days is not 51 independent observations. Volume is
        autocorrelated (lag-1 autocorrelation 0.66 in this sample) so the
        signals cluster into far fewer episodes, and 10-day forward windows
        overlap heavily. The HAC standard errors correct the t-statistic for
        this, but they cannot create information that is not there. This is
        the finding most likely to be a small-sample artefact, which is
        precisely why the out-of-sample test matters.
    """
    p = PARAMS["volume_rebound"]
    volume_multiple = p["volume_multiple"] if volume_multiple is None else volume_multiple
    max_hold = p["max_hold"] if max_hold is None else max_hold

    col = f"vol_ratio_{volume_window}"
    if col in df.columns:
        vr = df[col]
    elif "Volume" in df.columns:
        avg = df["Volume"].shift(1).rolling(volume_window, min_periods=volume_window // 2).mean()
        vr = df["Volume"] / avg
    else:
        raise KeyError("strategy_volume_rebound requires volume data.")

    # NaN volume ratio (a cleaned zero-volume print) is not a signal.
    entry = (vr > volume_multiple).fillna(False)

    return hold_positions(entry, max_hold).rename("S4_volume_rebound")


# --------------------------------------------------------------------------
# Registry
# --------------------------------------------------------------------------
STRATEGIES = {
    "S1_Momentum_Breakout": strategy_momentum,
    "S2_Mean_Reversion": strategy_mean_reversion,
    "S3_Regime_Aware": strategy_regime_aware,
    "S4_Volume_Rebound": strategy_volume_rebound,
}

STRATEGY_DESCRIPTIONS = {
    "S1_Momentum_Breakout": (
        "Long on a close above the prior 20-day high; exit after 10 days or on "
        "a close below the 20-day SMA."
    ),
    "S2_Mean_Reversion": (
        "Long when the close is >=2% below its 20-day SMA and RSI(14) < 40; "
        "exit after 3 days or on recovery above the SMA."
    ),
    "S3_Regime_Aware": (
        "Momentum rules in an established uptrend, mean-reversion rules in "
        "sideways or downtrending regimes; flat when the regime is undefined."
    ),
    "S4_Volume_Rebound": (
        "Long for 10 days after any day whose volume exceeds 1.5x its trailing "
        "20-day average, regardless of the direction of that day's move."
    ),
}


def build_all(df: pd.DataFrame) -> dict[str, pd.Series]:
    """Build every strategy's target series on a feature frame."""
    return {name: fn(df) for name, fn in STRATEGIES.items()}
