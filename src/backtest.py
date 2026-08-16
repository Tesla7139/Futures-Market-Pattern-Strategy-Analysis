"""
Vectorised daily backtesting engine.

EXECUTION MODEL (the most important assumption in the project)
--------------------------------------------------------------
A strategy produces a ``target`` series: the desired position for each date,
computed from information available at that date's CLOSE.

    target_t  = f(information up to and including close of day t)
    position_t = target_{t-1}          <-- enforced by ``.shift(1)``
    pnl_t      = position_t * return_t

So a signal observed at the close of day t is executed at that close, and the
first P&L it earns is day t+1's close-to-close return. The one-bar shift is
applied INSIDE the engine, not inside each strategy, so no strategy can forget
it. This is the single mechanism that prevents look-ahead bias in the P&L.

The assumption being made is that a position can be established at (or very
near) the closing print that generated the signal. On a liquid index future
with a closing auction this is realistic, and the slippage charge exists
precisely to pay for the difference. ``execution_lag`` allows the whole thing
to be delayed by further days as a robustness check - if a strategy's edge
disappears when execution is delayed by one day, the "edge" was really a
same-close artefact.

COSTS
-----
Costs are charged on the change in position:

    turnover_t = |position_t - position_{t-1}|
    cost_t     = turnover_t * (cost_bps + slippage_bps) / 10_000

A flat -> long -> flat cycle therefore pays the per-side charge twice, which
is the correct treatment of a round trip.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import config, metrics


@dataclass
class BacktestResult:
    """Everything produced by one backtest run."""

    name: str
    data: pd.DataFrame          # per-day: position, ret, gross, cost, net, equity
    trades: pd.DataFrame        # one row per completed trade
    cost_bps_per_side: float
    slippage_bps_per_side: float

    # -- convenience accessors -------------------------------------------
    @property
    def net_returns(self) -> pd.Series:
        return self.data["net_return"]

    @property
    def gross_returns(self) -> pd.Series:
        return self.data["gross_return"]

    @property
    def equity(self) -> pd.Series:
        return self.data["equity_net"]

    @property
    def position(self) -> pd.Series:
        return self.data["position"]

    def summary(self, bootstrap: bool = False) -> dict:
        out = metrics.summarise(
            self.net_returns,
            trades=self.trades,
            name=self.name,
            exposure=self.position,
            bootstrap=bootstrap,
        )
        # Before-cost figures, so a strategy that only works gross is visible.
        out["gross_ann_return"] = metrics.annualised_return(self.gross_returns)
        out["gross_sharpe"] = metrics.sharpe_ratio(self.gross_returns)
        out["gross_total_return"] = metrics.total_return(self.gross_returns)
        out["total_cost_drag"] = float(self.data["cost"].sum())
        out["ann_turnover"] = float(
            self.data["turnover"].mean() * config.TRADING_DAYS_PER_YEAR
        )
        out["cost_bps_round_trip"] = 2 * (self.cost_bps_per_side + self.slippage_bps_per_side)
        return out


# --------------------------------------------------------------------------
# Core engine
# --------------------------------------------------------------------------
def run_backtest(
    prices: pd.DataFrame,
    target: pd.Series,
    name: str = "strategy",
    cost_bps_per_side: float = None,
    slippage_bps_per_side: float = None,
    execution_lag: int = 1,
) -> BacktestResult:
    """Run one strategy over one price series.

    Parameters
    ----------
    prices
        Frame containing at least ``Close``. Its index defines the backtest
        window.
    target
        Desired position per date, computed from that date's close. Values are
        typically in {-1, 0, 1} but any float exposure is supported.
    execution_lag
        Number of days between signal and the position being live. 1 is the
        base case (see module docstring). Larger values are used in the
        robustness section.
    """
    cost_bps_per_side = (
        config.COST_BPS_PER_SIDE if cost_bps_per_side is None else cost_bps_per_side
    )
    slippage_bps_per_side = (
        config.SLIPPAGE_BPS_PER_SIDE
        if slippage_bps_per_side is None
        else slippage_bps_per_side
    )

    close = prices["Close"]
    ret = close.pct_change()

    # ---- the anti-look-ahead shift ------------------------------------
    position = (
        target.reindex(prices.index).astype(float).fillna(0.0).shift(execution_lag).fillna(0.0)
    )

    gross = position * ret.fillna(0.0)

    # Position at the start of the sample is 0, so the first turnover is the
    # cost of getting into the initial position - correctly charged.
    turnover = position.diff().abs().fillna(position.abs())
    per_side = (cost_bps_per_side + slippage_bps_per_side) / 10_000.0
    cost = turnover * per_side

    net = gross - cost

    data = pd.DataFrame(
        {
            "close": close,
            "market_return": ret,
            "target": target.reindex(prices.index).astype(float).fillna(0.0),
            "position": position,
            "gross_return": gross,
            "turnover": turnover,
            "cost": cost,
            "net_return": net,
        }
    )
    data["equity_gross"] = (1.0 + data["gross_return"]).cumprod()
    data["equity_net"] = (1.0 + data["net_return"]).cumprod()
    data["drawdown_net"] = data["equity_net"] / data["equity_net"].cummax() - 1.0

    trades = extract_trades(data)

    return BacktestResult(
        name=name,
        data=data,
        trades=trades,
        cost_bps_per_side=cost_bps_per_side,
        slippage_bps_per_side=slippage_bps_per_side,
    )


# --------------------------------------------------------------------------
# Trade extraction
# --------------------------------------------------------------------------
def extract_trades(data: pd.DataFrame) -> pd.DataFrame:
    """Convert a daily position series into a list of discrete trades.

    A trade is a maximal run of consecutive days on which the position is
    non-zero and keeps the same sign. Its return is the compounded NET daily
    return over that run, so entry and exit costs are already inside the trade
    P&L.
    """
    pos = data["position"]
    active = pos != 0
    if not active.any():
        return pd.DataFrame(
            columns=[
                "entry_date", "exit_date", "direction", "holding_days",
                "entry_price", "exit_price", "gross_return", "net_return", "cost",
            ]
        )

    # New trade whenever we go from flat to active, or flip sign.
    # NOTE: Series.shift on a boolean column upcasts to object, and `~` on an
    # object Series performs an INTEGER bitwise-not (False -> -1, which is
    # truthy). The explicit .astype(bool) keeps the negation logical; without
    # it every active day is marked as a new trade.
    sign = np.sign(pos)
    was_active = active.shift(1, fill_value=False).astype(bool)
    sign_changed = sign.ne(sign.shift(1))
    new_block = active & (~was_active | sign_changed)
    block_id = new_block.cumsum().where(active)

    rows = []
    for _, grp in data.groupby(block_id, dropna=True):
        gross_r = float((1.0 + grp["gross_return"]).prod() - 1.0)
        net_r = float((1.0 + grp["net_return"]).prod() - 1.0)
        rows.append(
            {
                "entry_date": grp.index[0],
                "exit_date": grp.index[-1],
                "direction": "long" if grp["position"].iloc[0] > 0 else "short",
                "holding_days": int(len(grp)),
                "entry_price": float(grp["close"].iloc[0]),
                "exit_price": float(grp["close"].iloc[-1]),
                "gross_return": gross_r,
                "net_return": net_r,
                "cost": float(grp["cost"].sum()),
            }
        )
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# Benchmark
# --------------------------------------------------------------------------
def buy_and_hold(prices: pd.DataFrame, name: str = "Buy & Hold") -> BacktestResult:
    """Always-long benchmark.

    Charged a single entry cost at the start of the window and nothing
    thereafter, which is the honest representation of a passive position
    (and slightly favours the benchmark, which is the right direction to err).
    """
    target = pd.Series(1.0, index=prices.index)
    return run_backtest(prices, target, name=name)


# --------------------------------------------------------------------------
# Regime-conditional attribution
# --------------------------------------------------------------------------
def performance_by_regime(
    result: BacktestResult, regimes: pd.Series, regime_name: str = "regime"
) -> pd.DataFrame:
    """Break a strategy's realised NET returns down by regime label.

    Note the returns are attributed to the regime prevailing on the day the
    P&L was earned, using the regime label from the PREVIOUS close (so the
    attribution itself does not peek).
    """
    reg = regimes.reindex(result.data.index).shift(1)
    df = pd.DataFrame({"ret": result.net_returns, "regime": reg}).dropna()

    rows = []
    for label, grp in df.groupby("regime"):
        r = grp["ret"]
        rows.append(
            {
                "strategy": result.name,
                "regime_type": regime_name,
                "regime": label,
                "days": len(r),
                "share_of_days": len(r) / len(df),
                "ann_return": metrics.annualised_return(r),
                "ann_volatility": metrics.annualised_volatility(r),
                "sharpe": metrics.sharpe_ratio(r),
                "max_drawdown": metrics.max_drawdown(r),
                "daily_hit_rate": metrics.hit_rate_daily(r),
                "total_return": metrics.total_return(r),
            }
        )
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# Sensitivity analysis
# --------------------------------------------------------------------------
def cost_sensitivity(
    prices: pd.DataFrame,
    target: pd.Series,
    name: str,
    round_trip_bps: list[float] = None,
) -> pd.DataFrame:
    """Re-run one strategy across a range of round-trip cost assumptions."""
    round_trip_bps = round_trip_bps or config.COST_SENSITIVITY_ROUND_TRIP_BPS
    rows = []
    for rt in round_trip_bps:
        res = run_backtest(
            prices, target, name=name,
            cost_bps_per_side=rt / 2.0, slippage_bps_per_side=0.0,
        )
        s = res.summary()
        rows.append(
            {
                "strategy": name,
                "round_trip_bps": rt,
                "ann_return": s["ann_return"],
                "sharpe": s["sharpe"],
                "max_drawdown": s["max_drawdown"],
                "n_trades": s["n_trades"],
                "total_return": s["total_return"],
            }
        )
    return pd.DataFrame(rows)


def parameter_sensitivity(
    prices: pd.DataFrame,
    build_target,
    param_grid: dict,
    name: str,
) -> pd.DataFrame:
    """Vary one parameter at a time and record the effect on performance.

    ``build_target`` is a callable taking the parameter value and returning a
    target position series.

    This is deliberately a ONE-AT-A-TIME sweep over a handful of values, not a
    full grid search. The purpose is to ask "is performance a plateau or a
    spike?", not to find the best parameter. A full grid search over this much
    data would simply select noise.
    """
    rows = []
    for param_name, values in param_grid.items():
        for v in values:
            target = build_target(**{param_name: v})
            res = run_backtest(prices, target, name=f"{name}[{param_name}={v}]")
            s = res.summary()
            rows.append(
                {
                    "strategy": name,
                    "parameter": param_name,
                    "value": v,
                    "ann_return": s["ann_return"],
                    "sharpe": s["sharpe"],
                    "max_drawdown": s["max_drawdown"],
                    "n_trades": s["n_trades"],
                    "win_rate": s["win_rate"],
                }
            )
    return pd.DataFrame(rows)


def execution_lag_sensitivity(
    prices: pd.DataFrame, target: pd.Series, name: str, lags: list[int] = (1, 2, 3)
) -> pd.DataFrame:
    """Delay execution by extra days.

    If an edge evaporates when the fill is delayed by a single day, it was
    never tradeable - it was an artefact of assuming a fill at the very close
    that produced the signal.
    """
    rows = []
    for lag in lags:
        res = run_backtest(prices, target, name=name, execution_lag=lag)
        s = res.summary()
        rows.append(
            {
                "strategy": name,
                "execution_lag_days": lag,
                "ann_return": s["ann_return"],
                "sharpe": s["sharpe"],
                "max_drawdown": s["max_drawdown"],
                "n_trades": s["n_trades"],
            }
        )
    return pd.DataFrame(rows)
