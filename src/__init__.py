"""
Futures Market Pattern & Strategy Analysis
==========================================

Research library for identifying recurring patterns in futures-market price,
volume and volatility data and converting them into simple, rule-based,
cost-aware trading strategies that are validated out of sample.

Modules
-------
config        Every assumption that affects a reported number.
data_loader   Download, quality inspection, cleaning, chronological splitting.
indicators    Backward-looking technical indicators and return/risk transforms.
patterns      Conditional forward-return event studies, statistics, regimes.
strategies    Rule-based strategies, each frozen after in-sample research.
backtest      Vectorised engine with explicit execution lag and costs.
metrics       Performance and risk metrics.
plotting      Shared Matplotlib styling used by the notebooks.
report        Generates results/*.md from computed DataFrames only.
"""

__version__ = "1.0.0"

from . import (  # noqa: F401
    backtest,
    config,
    data_loader,
    indicators,
    metrics,
    patterns,
    plotting,
    report,
    strategies,
)
