"""
Central configuration for the Futures Market Pattern & Strategy Analysis project.

Every assumption that affects a reported number lives here, so that the
provenance of any result can be traced to a single, explicit place.

NOTHING in this file is tuned to make a strategy look good. The cost and
slippage assumptions were fixed *before* any backtest was run, and the
in-sample / out-of-sample split fraction was fixed before any pattern
research was performed.
"""

from __future__ import annotations

from pathlib import Path

# --------------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------------
SRC_DIR = Path(__file__).resolve().parent
ROOT_DIR = SRC_DIR.parent

DATA_DIR = ROOT_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"

RESULTS_DIR = ROOT_DIR / "results"
CHARTS_DIR = RESULTS_DIR / "charts"

for _d in (RAW_DIR, PROCESSED_DIR, RESULTS_DIR, CHARTS_DIR):
    _d.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------------------------------
# Instruments
# --------------------------------------------------------------------------
# PRIMARY INSTRUMENT
# ------------------
# The stated target of this study is the NIFTY 50 futures contract. A
# continuous, survivorship-consistent NIFTY 50 futures series (with contract
# roll and open interest) is not available from a free, redistributable
# source; NSE distributes it only under licence. We therefore use the NIFTY 50
# *cash index* as the research proxy and disclose the limitation everywhere it
# matters (see README "Limitations" and results/final_results.md).
#
# What the proxy preserves: the price process that the future tracks. NIFTY
# futures trade within a narrow no-arbitrage band of the cash index, so daily
# OHLC pattern structure is very close.
#
# What the proxy does NOT preserve:
#   * basis / roll yield (a futures P&L includes convergence to spot),
#   * true contract volume and open interest,
#   * the overnight-gap structure of a contract that trades on a different
#     session calendar (e.g. GIFT NIFTY).
PRIMARY_TICKER = "^NSEI"
PRIMARY_NAME = "NIFTY 50 Index"
PRIMARY_LABEL = "NIFTY 50 Index (cash proxy for NIFTY 50 futures)"
PRIMARY_IS_PROXY = True

# CROSS-MARKET VALIDATION INSTRUMENT
# ----------------------------------
# A genuine, exchange-traded futures series with genuine front-month CONTRACT
# volume. This is used for two purposes:
#   1. To check that volume-based findings on the primary series are not an
#      artefact of the index "volume" field (which is not contract volume).
#   2. To test whether the patterns are market-specific or generic, which is
#      the honest way to ask "is this a real effect?".
CROSS_TICKER = "ES=F"
CROSS_NAME = "E-mini S&P 500 Futures (front month, continuous)"
CROSS_LABEL = "E-mini S&P 500 continuous front-month futures"

# --------------------------------------------------------------------------
# Sample period
# --------------------------------------------------------------------------
# Primary sample: ~5.6 years of daily data.
#
# Rationale for starting 2021-01-01 rather than earlier:
#   * It lands inside the 3-5 year target sample length for this study.
#   * It excludes the Feb-Mar 2020 COVID dislocation. That episode is a single
#     three-week event with 5-sigma daily moves; when it is inside the sample
#     it dominates every volatility-conditioned and mean-reversion statistic,
#     so results become a description of one event rather than of a repeatable
#     pattern.
#   * Excluding it is a choice that could flatter results, so we do NOT rely on
#     it: the robustness section re-runs the frozen strategies over the
#     extended history below (which *does* contain the COVID crash) and reports
#     whatever comes out.
START_DATE = "2021-01-01"
END_DATE = "2026-08-15"

# Extended history used only for the robustness / stress check.
EXTENDED_START_DATE = "2019-01-01"

# --------------------------------------------------------------------------
# In-sample / out-of-sample split
# --------------------------------------------------------------------------
# CHRONOLOGICAL split, fixed before any analysis. The time series is never
# shuffled. The out-of-sample block is the most recent 25% of trading days and
# is not touched until notebook 06.
IS_FRACTION = 0.75

# --------------------------------------------------------------------------
# Cost assumptions  (fixed a priori, not fitted)
# --------------------------------------------------------------------------
# Charged per SIDE, in basis points of traded notional, and applied to the
# absolute change in position. A full round trip therefore costs
# 2 * (COST_BPS_PER_SIDE + SLIPPAGE_BPS_PER_SIDE) = 6 bps.
#
# Justification for an index future traded by a professional participant:
#   * Exchange transaction charge on NSE index futures ~ 0.19 bps of notional.
#   * Clearing/brokerage for a prop participant ~ 0.3-1 bp.
#   * SEBI turnover fee + GST + stamp duty ~ 0.3 bp.
#   * CTT does not apply to index futures on the buy side; STT of 1.25 bps
#     applies to the SELL side of index futures.
#   Blending these gives roughly 1-2 bps per side; we take the top of that
#   range at 2.0 bps per side.
#
# Slippage: NIFTY futures quote a 0.05-point tick on a ~24,000 index level
# (~0.02 bps) and the top-of-book spread is typically one tick. 1.0 bp per side
# is therefore roughly 50x the half-spread, which is a deliberately
# conservative allowance for the fact that a daily-close signal cannot be
# filled exactly at the printed close.
COST_BPS_PER_SIDE = 2.0
SLIPPAGE_BPS_PER_SIDE = 1.0

# Round-trip cost levels used in the cost-sensitivity table (bps).
COST_SENSITIVITY_ROUND_TRIP_BPS = [0.0, 3.0, 6.0, 10.0, 20.0, 40.0]

# --------------------------------------------------------------------------
# Conventions
# --------------------------------------------------------------------------
TRADING_DAYS_PER_YEAR = 252

# Sharpe ratios are reported against a ZERO risk-free rate. This is the
# standard reporting convention and it is what makes strategies comparable to
# the buy-and-hold benchmark quoted the same way. It does flatter absolute
# Sharpe levels for a cash-index proxy: a real futures position is financed, so
# its return is already an excess return, whereas the cash index return is not.
# This is stated in the limitations rather than silently ignored.
RISK_FREE_RATE = 0.0

# Forward-return horizons used throughout the pattern research (trading days).
FORWARD_HORIZONS = [1, 3, 5, 10]

# Minimum number of signal observations before a conditional statistic is
# considered worth interpreting at all. Set a priori.
MIN_SIGNAL_OBS = 30

RANDOM_SEED = 20260816

__all__ = [n for n in dir() if not n.startswith("_")]
