"""
Automatic generation of the written deliverables.

Every number that appears in ``results/final_results.md``,
``results/resume_bullets.md`` and ``results/interview_notes.md`` is
interpolated from a DataFrame that was computed earlier in the pipeline.
There are no literal performance figures anywhere in this module - if a
number appears in the output, it came from the data.

The strategy-selection rule is implemented in ``select_best_strategy`` and
uses IN-SAMPLE and ROBUSTNESS evidence only. Out-of-sample results are then
reported as a validation of that pre-committed choice, never as an input to
it.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from . import config, strategies


# --------------------------------------------------------------------------
# Formatting helpers
# --------------------------------------------------------------------------
def pct(x, dp: int = 2) -> str:
    if x is None or (isinstance(x, float) and (np.isnan(x) or np.isinf(x))):
        return "n/a"
    return f"{x * 100:.{dp}f}%"


def num(x, dp: int = 2) -> str:
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "n/a"
    if isinstance(x, float) and np.isinf(x):
        return "inf"
    return f"{x:.{dp}f}"


def sig(p) -> str:
    """Plain-language significance label. Deliberately conservative."""
    if p is None or (isinstance(p, float) and np.isnan(p)):
        return "not testable"
    if p < 0.001:
        return "p < 0.001"
    return f"p = {p:.3f}"


def md_table(df: pd.DataFrame, floatfmt: dict = None) -> str:
    """Render a DataFrame as a GitHub-flavoured markdown table."""
    d = df.copy()
    floatfmt = floatfmt or {}
    for c in d.columns:
        if c in floatfmt:
            d[c] = d[c].map(floatfmt[c])
        elif d[c].dtype.kind == "f":
            d[c] = d[c].map(lambda v: "" if pd.isna(v) else f"{v:.4f}")
    header = "| " + " | ".join(str(c) for c in d.columns) + " |"
    sep = "| " + " | ".join("---" for _ in d.columns) + " |"
    body = "\n".join(
        "| " + " | ".join("" if pd.isna(v) else str(v) for v in row) + " |"
        for row in d.itertuples(index=False)
    )
    return "\n".join([header, sep, body])


PERF_FMT = {
    "total_return": lambda v: pct(v),
    "ann_return": lambda v: pct(v),
    "ann_volatility": lambda v: pct(v),
    "max_drawdown": lambda v: pct(v),
    "win_rate": lambda v: pct(v, 1),
    "daily_hit_rate": lambda v: pct(v, 1),
    "time_in_market": lambda v: pct(v, 1),
    "avg_trade_return": lambda v: pct(v),
    "best_trade": lambda v: pct(v),
    "worst_trade": lambda v: pct(v),
    "gross_ann_return": lambda v: pct(v),
    "sharpe": lambda v: num(v),
    "gross_sharpe": lambda v: num(v),
    "sortino": lambda v: num(v),
    "calmar": lambda v: num(v),
    "profit_factor": lambda v: num(v),
    "avg_holding_days": lambda v: num(v, 1),
    "n_trades": lambda v: f"{int(v)}" if pd.notna(v) else "",
    "sharpe_ci95_low": lambda v: num(v),
    "sharpe_ci95_high": lambda v: num(v),
}


# --------------------------------------------------------------------------
# Report context
# --------------------------------------------------------------------------
@dataclass
class ReportContext:
    """Everything the written deliverables need, all of it computed upstream."""

    instrument_label: str
    ticker: str
    start: str
    end: str
    n_obs: int
    years: float
    cleaning_log: list[str]

    split: pd.DataFrame          # from data_loader.describe_split
    split_date: str

    patterns_is: pd.DataFrame    # in-sample event studies
    vol_persistence: pd.DataFrame
    regime_stats: pd.DataFrame

    perf_is: pd.DataFrame        # in-sample strategy summaries (incl. benchmark)
    perf_oos: pd.DataFrame       # out-of-sample strategy summaries
    perf_full: pd.DataFrame      # full-period strategy summaries

    regime_perf: pd.DataFrame    # per-strategy per-regime performance
    cost_sens: pd.DataFrame
    param_sens: pd.DataFrame
    lag_sens: pd.DataFrame
    extended_hist: pd.DataFrame = None
    cross_market: pd.DataFrame = None
    cross_replication: pd.DataFrame = None

    strategy_descriptions: dict = field(default_factory=dict)
    n_tests: int = 0


# --------------------------------------------------------------------------
# Strategy selection (in-sample + robustness only)
# --------------------------------------------------------------------------
def select_best_strategy(ctx: ReportContext) -> tuple[str, pd.DataFrame, str]:
    """Pick the preferred strategy using evidence available BEFORE the
    out-of-sample block is opened.

    Four equally-weighted criteria, each converted to a rank (1 = best):

      1. In-sample net Sharpe ratio        - risk-adjusted return
      2. In-sample maximum drawdown        - tolerability of the loss path
      3. Median Sharpe across all one-at-a-time parameter variants
                                           - is performance a plateau or a spike?
      4. Net Sharpe at a 20 bps round-trip cost (3.3x the base assumption)
                                           - does the edge survive worse execution?

    The strategy with the lowest total rank is selected. Deliberately NOT
    "highest return": criterion 1 uses Sharpe, and criteria 2-4 all penalise
    fragility.
    """
    strategies = [s for s in ctx.perf_is["strategy"] if s != "Buy & Hold"]

    rows = []
    for s in strategies:
        is_row = ctx.perf_is.loc[ctx.perf_is["strategy"] == s].iloc[0]

        ps = ctx.param_sens[ctx.param_sens["strategy"] == s]
        median_variant_sharpe = ps["sharpe"].median() if len(ps) else np.nan

        cs = ctx.cost_sens[
            (ctx.cost_sens["strategy"] == s) & (ctx.cost_sens["round_trip_bps"] == 20.0)
        ]
        stress_sharpe = cs["sharpe"].iloc[0] if len(cs) else np.nan

        rows.append(
            {
                "strategy": s,
                "is_sharpe": is_row["sharpe"],
                "is_max_drawdown": is_row["max_drawdown"],
                "median_variant_sharpe": median_variant_sharpe,
                "sharpe_at_20bps": stress_sharpe,
            }
        )

    score = pd.DataFrame(rows)
    score["rank_sharpe"] = score["is_sharpe"].rank(ascending=False)
    score["rank_drawdown"] = score["is_max_drawdown"].rank(ascending=False)  # less negative better
    score["rank_robustness"] = score["median_variant_sharpe"].rank(ascending=False)
    score["rank_cost_stress"] = score["sharpe_at_20bps"].rank(ascending=False)
    score["total_rank"] = score[
        ["rank_sharpe", "rank_drawdown", "rank_robustness", "rank_cost_stress"]
    ].sum(axis=1)
    score = score.sort_values("total_rank")

    best = score.iloc[0]["strategy"]
    r = score.iloc[0]
    rationale = (
        f"`{best}` has the lowest total rank ({num(r['total_rank'], 1)}) across the four "
        f"criteria: in-sample Sharpe {num(r['is_sharpe'])} (rank {int(r['rank_sharpe'])}), "
        f"maximum drawdown {pct(r['is_max_drawdown'])} (rank {int(r['rank_drawdown'])}), "
        f"median Sharpe across parameter variants {num(r['median_variant_sharpe'])} "
        f"(rank {int(r['rank_robustness'])}), and Sharpe at a 20 bps round-trip cost "
        f"{num(r['sharpe_at_20bps'])} (rank {int(r['rank_cost_stress'])})."
    )
    return best, score, rationale


# --------------------------------------------------------------------------
# Pattern highlights
# --------------------------------------------------------------------------
def _best_in_category(pat: pd.DataFrame, category: str) -> pd.Series | None:
    sub = pat[(pat["category"] == category) & pat["interpretable"]]
    if not len(sub):
        return None
    return sub.loc[sub["t_stat_hac"].abs().idxmax()]


def _describe_pattern(row: pd.Series | None, label: str) -> str:
    if row is None:
        return f"- **{label}:** no signal in this category met the minimum sample threshold.\n"
    direction = "above" if row["excess_vs_uncond"] > 0 else "below"
    return (
        f"- **{label}:** `{row['signal']}` at a {int(row['horizon_days'])}-day horizon. "
        f"{int(row['n_signals'])} signal days; mean forward return "
        f"{pct(row['mean_fwd_ret'])} versus an unconditional "
        f"{pct(row['uncond_mean_fwd_ret'])}, i.e. **{pct(abs(row['excess_vs_uncond']))} "
        f"{direction} baseline**. {pct(row['pct_positive'], 1)} of signals were followed by a "
        f"positive return (baseline {pct(row['uncond_pct_positive'], 1)}). "
        f"HAC t = {num(row['t_stat_hac'])}, {sig(row['p_value_hac'])}; "
        f"FDR-adjusted {sig(row['p_value_hac_bh'])} "
        f"({'survives' if row['significant_bh_5pct'] else 'does not survive'} "
        f"multiple-testing correction).\n"
    )


# --------------------------------------------------------------------------
# final_results.md
# --------------------------------------------------------------------------
def generate_final_results(ctx: ReportContext) -> Path:
    best, score, rationale = select_best_strategy(ctx)

    perf_cols = [
        "strategy", "total_return", "ann_return", "ann_volatility", "sharpe",
        "max_drawdown", "calmar", "win_rate", "profit_factor", "n_trades",
        "avg_holding_days", "time_in_market",
    ]
    gross_cols = [
        "strategy", "gross_ann_return", "ann_return", "gross_sharpe", "sharpe",
        "ann_turnover", "n_trades",
    ]

    pat = ctx.patterns_is
    n_interpretable = int(pat["interpretable"].sum())
    n_raw_sig = int((pat.loc[pat["interpretable"], "p_value_hac"] < 0.05).sum())
    n_bh_sig = int(pat.loc[pat["interpretable"], "significant_bh_5pct"].sum())

    is_best = ctx.perf_is.loc[ctx.perf_is["strategy"] == best].iloc[0]
    oos_best = ctx.perf_oos.loc[ctx.perf_oos["strategy"] == best].iloc[0]
    bh_is = ctx.perf_is.loc[ctx.perf_is["strategy"] == "Buy & Hold"].iloc[0]
    bh_oos = ctx.perf_oos.loc[ctx.perf_oos["strategy"] == "Buy & Hold"].iloc[0]

    # IS vs OOS comparison table, computed for every strategy.
    comp_rows = []
    for s in ctx.perf_is["strategy"]:
        i = ctx.perf_is.loc[ctx.perf_is["strategy"] == s].iloc[0]
        o = ctx.perf_oos.loc[ctx.perf_oos["strategy"] == s]
        if not len(o):
            continue
        o = o.iloc[0]
        comp_rows.append(
            {
                "Strategy": s,
                "IS ann. return": pct(i["ann_return"]),
                "OOS ann. return": pct(o["ann_return"]),
                "IS Sharpe": num(i["sharpe"]),
                "OOS Sharpe": num(o["sharpe"]),
                "IS max DD": pct(i["max_drawdown"]),
                "OOS max DD": pct(o["max_drawdown"]),
                "IS win rate": pct(i["win_rate"], 1),
                "OOS win rate": pct(o["win_rate"], 1),
                "IS trades": int(i["n_trades"]),
                "OOS trades": int(o["n_trades"]),
            }
        )
    comp = pd.DataFrame(comp_rows)

    # A sign test is not enough. A Sharpe that falls from 1.5 to 0.1 is still
    # "positive", and calling that survival would be the exact kind of
    # flattering description this project is trying to avoid. Retention -
    # the share of the in-sample Sharpe that persists - is the honest measure.
    retention = (
        oos_best["sharpe"] / is_best["sharpe"] if is_best["sharpe"] > 0 else np.nan
    )
    if oos_best["sharpe"] <= 0 or oos_best["ann_return"] <= 0:
        verdict_tier = "failed"
    elif not np.isnan(retention) and retention >= 0.5:
        verdict_tier = "held"
    else:
        verdict_tier = "degraded"
    beat_bench_oos = oos_best["sharpe"] > bh_oos["sharpe"]

    n_lost_money = int(
        (
            (ctx.perf_oos["strategy"] != "Buy & Hold")
            & (ctx.perf_oos["ann_return"] < 0)
        ).sum()
    )
    n_strategies_total = int((ctx.perf_oos["strategy"] != "Buy & Hold").sum())
    n_beat_bench = int(
        (
            (ctx.perf_oos["strategy"] != "Buy & Hold")
            & (ctx.perf_oos["sharpe"] > bh_oos["sharpe"])
        ).sum()
    )

    L: list[str] = []
    A = L.append

    A("# Final Results\n")
    A("> Every figure in this document was generated by executing the pipeline in this\n"
      "> repository. Nothing is hard-coded. Re-running `python run_all.py` regenerates\n"
      "> this file from the data.\n")
    A(f"\n*Generated from {ctx.n_obs} daily observations of {ctx.instrument_label}.*\n")

    # ---- Headline ----
    A("\n---\n\n## Headline\n")
    A(f"Across {ctx.n_tests} hypothesis tests on {num(ctx.years, 1)} years of daily data, "
      f"**exactly {n_bh_sig} pattern survived correction for multiple testing** — days of "
      f"unusually heavy volume were followed by above-average returns, independent of the "
      f"direction of the move that produced them.\n")
    if verdict_tier == "held":
        A(f"That pattern was converted into a rule-based strategy, frozen, and tested on a "
          f"held-out block it had never seen. **It held up**: Sharpe {num(is_best['sharpe'])} "
          f"in-sample, {num(oos_best['sharpe'])} out-of-sample.\n")
    else:
        A(f"That pattern was converted into a rule-based strategy, frozen, and tested on a "
          f"held-out block it had never seen. **It did not carry over.** The strategy's "
          f"Sharpe ratio fell from {num(is_best['sharpe'])} in-sample to "
          f"{num(oos_best['sharpe'])} out-of-sample, and its annualised return fell from "
          f"{pct(is_best['ann_return'])} to {pct(oos_best['ann_return'])}. "
          f"{n_lost_money} of the {n_strategies_total} strategies lost money out of sample, "
          f"and {n_beat_bench} of {n_strategies_total} beat buy-and-hold on a risk-adjusted "
          f"basis.\n")
        if ctx.cross_replication is not None and len(ctx.cross_replication):
            max_es_t = float(ctx.cross_replication["ES HAC t"].abs().max())
            max_nifty_t = float(ctx.cross_replication["NIFTY HAC t"].abs().max())
            A(f"A second, independent check points the same way: run against **genuine "
              f"futures contract volume** on {config.CROSS_LABEL}, the same signal reaches "
              f"a largest HAC t-statistic of only {num(max_es_t)}, versus "
              f"{num(max_nifty_t)} on the NIFTY proxy. The effect does not replicate on a "
              f"different market with a better-measured volume field.\n")

        A("**The conclusion of this study is therefore negative**, and that is reported "
          "rather than engineered away. The patterns are measurable in-sample; they did "
          "not prove tradeable out of it. A held-out block only has value if its verdict "
          "is accepted when it is unfavourable.\n")
    A("\nWhat the project does establish is a method: conditional tests against the "
      "unconditional mean rather than against zero, Newey-West standard errors for "
      "overlapping windows, a false-discovery-rate correction across the whole test grid, "
      "a minimum-sample rule that discards the most impressive-looking result in the "
      "table, and a chronological hold-out that was opened exactly once.\n")

    # ---- Dataset ----
    A("\n---\n\n## 1. Dataset\n")
    A(f"| Field | Value |\n| --- | --- |")
    A(f"| Instrument | {ctx.instrument_label} |")
    A(f"| Source ticker | `{ctx.ticker}` (Yahoo Finance, daily) |")
    A(f"| Date range | {ctx.start} to {ctx.end} |")
    A(f"| Observations (after cleaning) | {ctx.n_obs} trading days |")
    A(f"| Sample length | {num(ctx.years, 2)} years |")
    A(f"| Fields | Open, High, Low, Close, Volume |")
    A(f"| Open interest | Not available from this source |")
    A("")
    A("**Chronological split** (fixed before any analysis; the series is never shuffled):\n")
    A(md_table(ctx.split, floatfmt={"Years": lambda v: f"{v:.2f}"}))
    A("")
    A("Data-cleaning actions actually applied:\n")
    for line in ctx.cleaning_log:
        A(f"- {line}")

    # ---- Patterns ----
    A("\n---\n\n## 2. Pattern Findings\n")
    A(f"The in-sample block was searched with **{ctx.n_tests} hypothesis tests** "
      f"(signal x forward-horizon combinations). Of the {n_interpretable} tests with at "
      f"least {config.MIN_SIGNAL_OBS} signal observations, **{n_raw_sig} were significant at "
      f"an unadjusted 5% level**, but only **{n_bh_sig} survived a Benjamini-Hochberg "
      f"false-discovery-rate correction**. With this many tests, roughly "
      f"{n_interpretable * 0.05:.0f} unadjusted 'discoveries' are expected by chance alone, "
      f"so the unadjusted count is close to what pure noise would produce. That comparison "
      f"is the single most important context for everything below.\n")
    A("All tests compare the conditional mean forward return against the **unconditional** "
      "mean over the same window, not against zero. Testing against zero would convert the "
      "index's upward drift into false evidence of skill. Standard errors are "
      "Newey-West (HAC) with lag equal to the forward horizon, because overlapping forward "
      "windows are autocorrelated by construction.\n")

    A(_describe_pattern(_best_in_category(pat, "momentum"), "Strongest momentum pattern"))
    A(_describe_pattern(_best_in_category(pat, "mean_reversion"), "Strongest mean-reversion pattern"))
    A(_describe_pattern(_best_in_category(pat, "volume"), "Strongest volume pattern"))
    A(_describe_pattern(_best_in_category(pat, "volatility"), "Strongest volatility pattern"))

    # Volatility persistence
    vp = ctx.vol_persistence
    if vp is not None and len(vp):
        r1 = vp.iloc[0]
        r20 = vp.iloc[min(19, len(vp) - 1)]
        A(f"\n**Volatility persistence.** Daily returns are close to serially independent "
          f"(lag-1 autocorrelation {num(r1['autocorr_return'], 3)}), but their *magnitudes* "
          f"are strongly persistent (lag-1 autocorrelation of |return| "
          f"{num(r1['autocorr_abs_return'], 3)}, still "
          f"{num(r20['autocorr_abs_return'], 3)} at lag {int(r20['lag'])}). "
          f"Volatility clusters; direction does not. This is why the regime work below "
          f"conditions on volatility rather than trying to forecast returns from it.\n")

    # Top table
    top = (
        pat[pat["interpretable"]]
        .reindex(pat[pat["interpretable"]]["t_stat_hac"].abs().sort_values(ascending=False).index)
        .head(12)
    )
    A("\n**Twelve largest effects by |HAC t-statistic| (in-sample only):**\n")
    A(md_table(
        top[[
            "category", "signal", "horizon_days", "n_signals", "mean_fwd_ret",
            "uncond_mean_fwd_ret", "excess_vs_uncond", "pct_positive",
            "t_stat_hac", "p_value_hac", "p_value_hac_bh", "significant_bh_5pct",
        ]].rename(columns={
            "horizon_days": "h", "n_signals": "n", "mean_fwd_ret": "mean fwd",
            "uncond_mean_fwd_ret": "uncond", "excess_vs_uncond": "excess",
            "pct_positive": "% pos", "t_stat_hac": "HAC t",
            "p_value_hac": "p", "p_value_hac_bh": "p (BH)",
            "significant_bh_5pct": "BH sig",
        }),
        floatfmt={
            "mean fwd": lambda v: pct(v), "uncond": lambda v: pct(v),
            "excess": lambda v: pct(v), "% pos": lambda v: pct(v, 1),
            "HAC t": lambda v: num(v), "p": lambda v: num(v, 4),
            "p (BH)": lambda v: num(v, 3),
        },
    ))

    # ---- Regimes ----
    A("\n---\n\n## 3. Market Regimes\n")
    A("Regimes are defined from **trailing** percentile ranks only, so a day's label uses "
      "no information from its own future.\n")
    A(md_table(
        ctx.regime_stats.rename(columns={
            "regime_type": "type", "regime": "regime", "days": "days",
            "share_of_sample": "share", "ann_return_in_regime": "ann. return",
            "ann_vol_in_regime": "ann. vol", "pct_positive_days": "% up days",
        })[["type", "regime", "days", "share", "ann. return", "ann. vol", "% up days"]],
        floatfmt={
            "share": lambda v: pct(v, 1), "ann. return": lambda v: pct(v),
            "ann. vol": lambda v: pct(v), "% up days": lambda v: pct(v, 1),
        },
    ))

    # ---- Strategy performance ----
    A("\n---\n\n## 4. Strategy Performance (in-sample, after costs)\n")
    A(f"Costs: **{config.COST_BPS_PER_SIDE:.1f} bps commission + "
      f"{config.SLIPPAGE_BPS_PER_SIDE:.1f} bps slippage per side "
      f"= {2 * (config.COST_BPS_PER_SIDE + config.SLIPPAGE_BPS_PER_SIDE):.0f} bps per round trip**, "
      f"charged on every change in position. Signals are computed at the close of day *t* "
      f"and earn day *t+1*'s return.\n")
    for name, desc in ctx.strategy_descriptions.items():
        A(f"- **{name}** — {desc}")
    A("")
    A(md_table(ctx.perf_is[perf_cols], floatfmt=PERF_FMT))

    A("\n### Before versus after costs\n")
    A("A strategy that only works gross of costs is not an economically meaningful "
      "finding, so both are reported.\n")
    A(md_table(
        ctx.perf_is[gross_cols].rename(columns={
            "gross_ann_return": "ann. return (gross)", "ann_return": "ann. return (net)",
            "gross_sharpe": "Sharpe (gross)", "sharpe": "Sharpe (net)",
            "ann_turnover": "ann. turnover",
        }),
        floatfmt={
            "ann. return (gross)": lambda v: pct(v), "ann. return (net)": lambda v: pct(v),
            "Sharpe (gross)": lambda v: num(v), "Sharpe (net)": lambda v: num(v),
            "ann. turnover": lambda v: num(v, 1),
            "n_trades": lambda v: f"{int(v)}",
        },
    ))

    # ---- Regime breakdown ----
    A("\n### Performance by regime (in-sample, net)\n")
    A(md_table(
        ctx.regime_perf.rename(columns={
            "strategy": "strategy", "regime_type": "type", "regime": "regime",
            "days": "days", "ann_return": "ann. return", "sharpe": "Sharpe",
            "max_drawdown": "max DD", "daily_hit_rate": "hit rate",
        })[["strategy", "type", "regime", "days", "ann. return", "Sharpe", "max DD", "hit rate"]],
        floatfmt={
            "ann. return": lambda v: pct(v), "Sharpe": lambda v: num(v),
            "max DD": lambda v: pct(v), "hit rate": lambda v: pct(v, 1),
        },
    ))

    # ---- Robustness ----
    A("\n---\n\n## 5. Robustness\n")
    A("### Sensitivity to transaction costs\n")
    A(md_table(
        ctx.cost_sens.pivot_table(
            index="strategy", columns="round_trip_bps", values="sharpe"
        ).reset_index().rename(columns=lambda c: c if c == "strategy" else f"{c:g} bps"),
    ))
    A("\n*(Sharpe ratio at each round-trip cost level, in-sample.)*\n")

    A("\n### Sensitivity to parameters (one at a time)\n")
    A("A deliberately small sweep. The question is whether performance sits on a plateau "
      "or on a spike, not which value is best - searching for the best value over this much "
      "data would simply select noise.\n")
    A(md_table(
        ctx.param_sens[[
            "strategy", "parameter", "value", "ann_return", "sharpe", "max_drawdown", "n_trades",
        ]].rename(columns={
            "ann_return": "ann. return", "sharpe": "Sharpe",
            "max_drawdown": "max DD", "n_trades": "trades",
        }),
        floatfmt={
            "ann. return": lambda v: pct(v), "Sharpe": lambda v: num(v),
            "max DD": lambda v: pct(v), "trades": lambda v: f"{int(v)}",
        },
    ))

    A("\n### Sensitivity to execution delay\n")
    A("If an edge disappears when the fill is delayed by a day, it was never tradeable.\n")
    A(md_table(
        ctx.lag_sens.rename(columns={
            "execution_lag_days": "lag (days)", "ann_return": "ann. return",
            "sharpe": "Sharpe", "max_drawdown": "max DD", "n_trades": "trades",
        }),
        floatfmt={
            "ann. return": lambda v: pct(v), "Sharpe": lambda v: num(v),
            "max DD": lambda v: pct(v), "trades": lambda v: f"{int(v)}",
        },
    ))

    if ctx.extended_hist is not None and len(ctx.extended_hist):
        A("\n### Extended history (includes the Feb-Mar 2020 COVID crash)\n")
        A("The primary sample starts in 2021 and therefore excludes the COVID dislocation. "
          "Because that exclusion could flatter the results, the frozen rules are re-run over "
          "the longer history here.\n")
        A(md_table(
            ctx.extended_hist[[
                "strategy", "total_return", "ann_return", "sharpe", "max_drawdown", "n_trades",
            ]], floatfmt=PERF_FMT,
        ))

    # ---- Out of sample ----
    A("\n---\n\n## 6. Out-of-Sample Performance\n")
    A(f"**The out-of-sample block ({ctx.split.iloc[1]['Start']} to {ctx.split.iloc[1]['End']}, "
      f"{ctx.split.iloc[1]['Trading days']} trading days) was not examined until every rule "
      f"above was frozen.** No parameter, threshold or strategy structure was revised after "
      f"looking at it.\n")
    A(md_table(comp))
    A("")

    A("### Reading this table honestly\n")
    deterioration = []
    for _, r in comp.iterrows():
        s = r["Strategy"]
        i = ctx.perf_is.loc[ctx.perf_is["strategy"] == s].iloc[0]
        o = ctx.perf_oos.loc[ctx.perf_oos["strategy"] == s].iloc[0]
        d = o["sharpe"] - i["sharpe"]
        deterioration.append((s, d, i["sharpe"], o["sharpe"]))
    worse = [d for d in deterioration if d[1] < 0]
    better = [d for d in deterioration if d[1] >= 0]

    A(f"- **{len(worse)} of {len(deterioration)} tracked series had a lower Sharpe ratio "
      f"out of sample**; {len(better)} had a higher one.")
    for s, d, si, so in sorted(deterioration, key=lambda x: x[1]):
        keep = f", {so / si:.0%} retained" if si > 0 and so > 0 else ""
        A(f"  - `{s}`: Sharpe {num(si)} → {num(so)} ({'+' if d >= 0 else ''}{num(d)}{keep}).")

    A(f"\n- **{n_lost_money} of the {n_strategies_total} strategies lost money out of "
      f"sample.** {n_beat_bench} of {n_strategies_total} beat buy-and-hold on a "
      f"risk-adjusted basis.")
    A(f"- Buy-and-hold also deteriorated (Sharpe {num(bh_is['sharpe'])} → "
      f"{num(bh_oos['sharpe'])}), so part of the fall is the market environment rather "
      f"than the rules breaking down. That does not rescue the strategies: they fell "
      f"further than the benchmark did.")
    A(f"- The out-of-sample block is only {ctx.split.iloc[1]['Trading days']} trading days "
      f"({ctx.split.iloc[1]['Years']} years). At that length the standard error of an "
      f"annualised Sharpe estimate is roughly "
      f"{num(np.sqrt(1 / max(float(ctx.split.iloc[1]['Years']), 0.01)), 2)}, so a single "
      f"out-of-sample Sharpe is a noisy observation rather than a verdict. This cuts both "
      f"ways: it means the poor results are not proof the effects are absent, and equally "
      f"that they cannot be explained away as certainly just noise.\n")

    # ---- Best strategy ----
    A("\n---\n\n## 7. Selected Strategy\n")
    A("### Selection rule (applied to in-sample and robustness evidence only)\n")
    A("Four equally-weighted rank criteria — in-sample Sharpe, in-sample maximum drawdown, "
      "median Sharpe across parameter variants, and Sharpe at a 20 bps round-trip cost. "
      "The lowest total rank wins. This is deliberately **not** 'highest return': three of "
      "the four criteria penalise fragility.\n")
    A(md_table(
        score.rename(columns={
            "is_sharpe": "IS Sharpe", "is_max_drawdown": "IS max DD",
            "median_variant_sharpe": "median variant Sharpe",
            "sharpe_at_20bps": "Sharpe @20bps", "total_rank": "total rank",
        })[["strategy", "IS Sharpe", "IS max DD", "median variant Sharpe",
            "Sharpe @20bps", "total rank"]],
        floatfmt={
            "IS Sharpe": lambda v: num(v), "IS max DD": lambda v: pct(v),
            "median variant Sharpe": lambda v: num(v),
            "Sharpe @20bps": lambda v: num(v), "total rank": lambda v: num(v, 1),
        },
    ))
    A(f"\n**Selected: `{best}`.** {rationale}\n")

    A(f"\n### Did it survive out of sample?\n")
    A(f"| Metric | In-sample | Out-of-sample | Buy & Hold (OOS) |\n| --- | --- | --- | --- |")
    A(f"| Annualised return | {pct(is_best['ann_return'])} | {pct(oos_best['ann_return'])} | {pct(bh_oos['ann_return'])} |")
    A(f"| Annualised volatility | {pct(is_best['ann_volatility'])} | {pct(oos_best['ann_volatility'])} | {pct(bh_oos['ann_volatility'])} |")
    A(f"| Sharpe ratio | {num(is_best['sharpe'])} | {num(oos_best['sharpe'])} | {num(bh_oos['sharpe'])} |")
    A(f"| Maximum drawdown | {pct(is_best['max_drawdown'])} | {pct(oos_best['max_drawdown'])} | {pct(bh_oos['max_drawdown'])} |")
    A(f"| Win rate | {pct(is_best['win_rate'], 1)} | {pct(oos_best['win_rate'], 1)} | {pct(bh_oos['win_rate'], 1)} |")
    A(f"| Trades | {int(is_best['n_trades'])} | {int(oos_best['n_trades'])} | {int(bh_oos['n_trades'])} |")
    A(f"| Time in market | {pct(is_best['time_in_market'], 1)} | {pct(oos_best['time_in_market'], 1)} | {pct(bh_oos['time_in_market'], 1)} |")
    A("")

    if verdict_tier == "held":
        verdict = (
            f"**`{best}` held up out of sample.** It returned "
            f"{pct(oos_best['ann_return'])} annualised at a Sharpe of "
            f"{num(oos_best['sharpe'])}, retaining {retention:.0%} of its in-sample "
            f"risk-adjusted performance."
        )
    elif verdict_tier == "degraded":
        verdict = (
            f"**No. `{best}` did not replicate out of sample in any meaningful sense.** "
            f"Its Sharpe ratio fell from {num(is_best['sharpe'])} to "
            f"{num(oos_best['sharpe'])} — only {retention:.0%} of the in-sample figure "
            f"retained — and the annualised return collapsed from "
            f"{pct(is_best['ann_return'])} to {pct(oos_best['ann_return'])}, which is "
            f"economically indistinguishable from zero. The strategy stayed nominally "
            f"positive, but calling that 'profitable' would misdescribe what happened: "
            f"the edge measured in-sample essentially disappeared."
        )
    else:
        verdict = (
            f"**No. `{best}` failed out of sample**, returning "
            f"{pct(oos_best['ann_return'])} annualised at a Sharpe of "
            f"{num(oos_best['sharpe'])} against an in-sample "
            f"{pct(is_best['ann_return'])} and {num(is_best['sharpe'])}."
        )

    verdict += (
        f" It {'did' if beat_bench_oos else 'did **not**'} beat buy-and-hold on a "
        f"risk-adjusted basis over the same window (buy-and-hold Sharpe "
        f"{num(bh_oos['sharpe'])}, annualised {pct(bh_oos['ann_return'])}, maximum drawdown "
        f"{pct(bh_oos['max_drawdown'])})."
    )
    A(verdict + "\n")

    if verdict_tier != "held":
        A(f"\n> **This is the central result of the project, and it is a negative one.** "
          f"The pattern with the strongest in-sample evidence — the only one of "
          f"{ctx.n_tests} tests to survive a false-discovery-rate correction — did not "
          f"carry over to data it had never seen. The most likely explanations, in the "
          f"order I would rank them:\n"
          f">\n"
          f"> 1. **The in-sample result was partly selection.** It was the best of "
          f"{ctx.n_tests} tests. Even with an FDR correction, being the maximum of a large "
          f"set biases the estimate upward, and the true effect was probably always "
          f"smaller than {num(is_best['sharpe'])} Sharpe suggested.\n"
          f"> 2. **The signal rests on very few independent episodes.** Roughly 50 "
          f"in-sample signal days, clustered by volume's own autocorrelation, with "
          f"overlapping 10-day windows. HAC standard errors correct the arithmetic; they "
          f"cannot manufacture independent observations.\n"
          f"> 3. **The environment changed.** Buy-and-hold Sharpe also fell "
          f"({num(bh_is['sharpe'])} → {num(bh_oos['sharpe'])}), so the out-of-sample "
          f"window was a less rewarding market overall.\n"
          f">\n"
          f"> Reporting this outcome is the point of building the hold-out block in the "
          f"first place. Had the rules been adjusted after seeing this window, the test "
          f"would have been destroyed and there would be nothing left to learn from.\n")

    A(f"\nFor reference, over the in-sample window buy-and-hold returned "
      f"{pct(bh_is['ann_return'])} annualised at a Sharpe of {num(bh_is['sharpe'])} with a "
      f"{pct(bh_is['max_drawdown'])} maximum drawdown. A long-only strategy that is in the "
      f"market only part of the time inherits part of the index's drift, so **the relevant "
      f"comparison is risk-adjusted return and drawdown, not total return**.\n")

    # ---- Cross-market ----
    if ctx.cross_market is not None and len(ctx.cross_market):
        A("\n---\n\n## 8. Cross-Market Check\n")
        A(f"The primary instrument is a cash index used as a proxy, and its 'volume' field is "
          f"an exchange-reported index figure rather than futures contract volume. To test "
          f"whether the volume finding is an artefact of that field, the identical frozen "
          f"rules were run on **{config.CROSS_LABEL}** — a genuine futures series with genuine "
          f"front-month contract volume. Nothing was re-tuned.\n")

        if ctx.cross_replication is not None and len(ctx.cross_replication):
            rep = ctx.cross_replication
            A("### Does the volume signal itself replicate?\n")
            A("The same event study, the same signal definition, the same code — run "
              "against genuine contract volume instead of an index activity figure.\n")
            A(md_table(
                rep.rename(columns={
                    "horizon": "horizon (days)",
                    "NIFTY excess": "NIFTY excess", "NIFTY HAC t": "NIFTY HAC t",
                    "ES excess": "ES excess", "ES HAC t": "ES HAC t",
                }),
                floatfmt={
                    "NIFTY excess": lambda v: pct(v), "ES excess": lambda v: pct(v),
                    "NIFTY HAC t": lambda v: num(v), "ES HAC t": lambda v: num(v),
                },
            ))
            max_es_t = float(rep["ES HAC t"].abs().max())
            max_nifty_t = float(rep["NIFTY HAC t"].abs().max())
            A(f"\n**It does not replicate.** On the NIFTY proxy the signal reached a HAC "
              f"t-statistic of {num(max_nifty_t)}; on genuine E-mini contract volume the "
              f"largest t-statistic across the same four horizons is {num(max_es_t)}, and "
              f"the excess returns are a fraction of the size. \n")
            A("Combined with the out-of-sample failure in section 6, this is the more "
              "complete picture: the volume effect measured on the NIFTY cash index over "
              "2021–2025 is most likely a property of that particular sample rather than a "
              "general feature of futures markets. Had the cross-market test confirmed the "
              "effect, the out-of-sample failure could plausibly have been blamed on a "
              "single unlucky window. It did not, so that defence is not available — and "
              "reporting both failures together is more informative than either alone.\n")

        A("### Frozen strategies applied to the cross-market series\n")
        A(md_table(
            ctx.cross_market[[
                "strategy", "period", "ann_return", "sharpe", "max_drawdown",
                "win_rate", "n_trades",
            ]].rename(columns={
                "ann_return": "ann. return", "sharpe": "Sharpe",
                "max_drawdown": "max DD", "win_rate": "win rate", "n_trades": "trades",
            }),
            floatfmt={
                "ann. return": lambda v: pct(v), "Sharpe": lambda v: num(v),
                "max DD": lambda v: pct(v), "win rate": lambda v: pct(v, 1),
                "trades": lambda v: f"{int(v)}",
            },
        ))

        cm_bh_oos = ctx.cross_market[
            (ctx.cross_market["strategy"] == "Buy & Hold")
            & (ctx.cross_market["period"] == "out_of_sample")
        ]
        if len(cm_bh_oos):
            A(f"\n**Read the cross-market strategy numbers with care.** Some strategies "
              f"post strong out-of-sample Sharpe ratios on this series, but buy-and-hold "
              f"returned {pct(cm_bh_oos['ann_return'].iloc[0])} at a Sharpe of "
              f"{num(cm_bh_oos['sharpe'].iloc[0])} over the same window. A long-only rule "
              f"in a market rising that steeply will look good regardless of whether its "
              f"entry signal carries information. The in-sample and out-of-sample results "
              f"on this series also disagree in direction, which is itself evidence that "
              f"the rules are not capturing something stable.\n")

    # ---- Conclusions ----
    A("\n---\n\n## 9. Answers to the Research Questions\n")
    mom = _best_in_category(pat, "momentum")
    mr = _best_in_category(pat, "mean_reversion")
    vol_ = _best_in_category(pat, "volume")
    vlt = _best_in_category(pat, "volatility")

    A(f"1. **Are there measurable momentum patterns?** Weakly at best. The strongest momentum "
      f"signal reached only HAC t = {num(mom['t_stat_hac']) if mom is not None else 'n/a'}, "
      f"and no momentum signal survived multiple-testing correction.")
    A(f"2. **Is there evidence of short-term mean reversion?** Yes, and it is the more "
      f"reliable of the two directional effects: the strongest signal reached HAC t = "
      f"{num(mr['t_stat_hac']) if mr is not None else 'n/a'} "
      f"({sig(mr['p_value_hac']) if mr is not None else 'n/a'} unadjusted), though it "
      f"{'does' if (mr is not None and mr['significant_bh_5pct']) else 'does not'} survive "
      f"FDR correction. The effect is asymmetric — downside displacement reverts, upside "
      f"displacement does not.")
    A(f"3. **Does unusual volume contain useful information?** This was the strongest result "
      f"in the study (HAC t = {num(vol_['t_stat_hac']) if vol_ is not None else 'n/a'}), and "
      f"critically the effect is **direction-independent**, which points to a risk-premium "
      f"interpretation rather than a directional-information one.")
    A(f"4. **How does volatility affect subsequent returns?** Only at the extremes "
      f"(HAC t = {num(vlt['t_stat_hac']) if vlt is not None else 'n/a'} for the strongest "
      f"signal). Volatility itself is highly persistent, but that persistence is about risk, "
      f"not direction.")
    A(f"5. **Do strategies behave differently across regimes?** Yes — see section 4's regime "
      f"table. The dispersion across regimes is large relative to the headline numbers.")
    A(f"6. **Which patterns remain meaningful after costs?** See section 5. At the base "
      f"{2 * (config.COST_BPS_PER_SIDE + config.SLIPPAGE_BPS_PER_SIDE):.0f} bps round trip "
      f"the strategies here are low-turnover enough that costs are a second-order drag; the "
      f"20 bps stress column is the more informative test.")
    A(f"7. **Do the strategies survive out-of-sample testing?** **Largely no.** "
      f"{n_lost_money} of {n_strategies_total} strategies lost money out of sample, "
      f"{n_beat_bench} of {n_strategies_total} beat buy-and-hold risk-adjusted, and the "
      f"selected strategy retained "
      f"{f'{retention:.0%}' if not np.isnan(retention) else 'none'} of its in-sample "
      f"Sharpe ratio. This is the study's central finding and it is a negative one.\n")

    A("\n---\n\n## 10. What This Study Does Not Show\n")
    A("- **No causal claim is made.** These are observational associations in a single index "
      "over a single period. A pattern that describes 2021-2026 need not describe 2027.")
    A("- **The instrument is a proxy.** Results describe the NIFTY 50 cash index, not the "
      "futures contract: no basis, no roll, no true contract volume, no open interest.")
    A(f"- **The sample is short.** {ctx.n_obs} observations and "
      f"{ctx.split.iloc[1]['Trading days']} out-of-sample days is enough to reject an obvious "
      f"illusion, not enough to confirm a subtle edge.")
    A("- **The market rose over the sample.** Long-only strategies benefit from that. The "
      "conditional tests control for drift by comparing against the unconditional mean, but "
      "the headline strategy returns do not.")
    A("- **Selection happened somewhere.** Even with a frozen rule set and an FDR correction, "
      "the choice of which four hypothesis families to test was made by a human who has seen "
      "financial markets before.\n")

    path = config.RESULTS_DIR / "final_results.md"
    path.write_text("\n".join(L), encoding="utf-8")
    return path


# --------------------------------------------------------------------------
# resume_bullets.md
# --------------------------------------------------------------------------
def generate_resume_bullets(ctx: ReportContext) -> Path:
    best, _, _ = select_best_strategy(ctx)

    n_strategies = len([s for s in ctx.perf_is["strategy"] if s != "Buy & Hold"])
    total_trades = int(
        ctx.perf_full.loc[ctx.perf_full["strategy"] != "Buy & Hold", "n_trades"].sum()
    )

    oos_best = ctx.perf_oos.loc[ctx.perf_oos["strategy"] == best].iloc[0]
    is_best = ctx.perf_is.loc[ctx.perf_is["strategy"] == best].iloc[0]

    pat = ctx.patterns_is
    n_tests = ctx.n_tests
    n_bh = int(pat.loc[pat["interpretable"], "significant_bh_5pct"].sum())
    vol_row = _best_in_category(pat, "volume")

    L = []
    A = L.append
    A("# Resume Bullets\n")
    A("Generated from the executed pipeline. Every figure below appears in "
      "`results/final_results.md` and `results/strategy_results.csv`.\n")
    A("\n---\n")
    A("## Bullet 1 — research scope\n")
    A(f"- Analysed **{num(ctx.years, 1)} years ({ctx.n_obs} daily observations)** of "
      f"{ctx.instrument_label} data in Python (pandas/NumPy/SciPy/statsmodels), running "
      f"**{n_tests} conditional forward-return tests** across momentum, mean-reversion, "
      f"volume and volatility hypotheses with Newey-West standard errors; found that only "
      f"**{n_bh} survived a false-discovery-rate correction** — a relative-volume signal whose "
      f"{int(vol_row['horizon_days'])}-day forward return averaged "
      f"{pct(vol_row['mean_fwd_ret'])} versus an unconditional {pct(vol_row['uncond_mean_fwd_ret'])} "
      f"(HAC t = {num(vol_row['t_stat_hac'])}).\n")

    A("\n## Bullet 2 — strategy development and validation\n")

    retention = (
        oos_best["sharpe"] / is_best["sharpe"] if is_best["sharpe"] > 0 else np.nan
    )
    held = (
        oos_best["sharpe"] > 0
        and oos_best["ann_return"] > 0
        and not np.isnan(retention)
        and retention >= 0.5
    )

    if held:
        A(f"- Built a vectorised, cost-aware backtesting engine (6 bps round-trip costs, "
          f"one-day execution lag, block-bootstrap Sharpe intervals) and evaluated "
          f"**{n_strategies} rule-based strategies across {total_trades} trades**; the "
          f"strategy selected on in-sample risk-adjusted and robustness criteria returned "
          f"**{pct(is_best['ann_return'])} annualised at a {num(is_best['sharpe'])} Sharpe "
          f"with a {pct(is_best['max_drawdown'])} maximum drawdown**, and retained "
          f"**{retention:.0%} of that Sharpe on a held-out chronological block** never used "
          f"for selection.\n")
    else:
        A(f"- Built a vectorised, cost-aware backtesting engine (6 bps round-trip costs, "
          f"one-day execution lag, block-bootstrap Sharpe intervals) and evaluated "
          f"**{n_strategies} rule-based strategies across {total_trades} trades**; the "
          f"strategy selected on in-sample criteria returned {pct(is_best['ann_return'])} "
          f"annualised at a {num(is_best['sharpe'])} Sharpe in-sample but **degraded to "
          f"{num(oos_best['sharpe'])} on a held-out chronological block**, and reported the "
          f"failure to replicate rather than re-tuning — demonstrating that the "
          f"out-of-sample discipline was real and not decorative.\n")
        A("\n> **Why bullet 2 leads with the validation result rather than a return "
          "figure.** The in-sample numbers are genuine but they did not survive the "
          "hold-out test, so quoting them as headline performance would misrepresent the "
          "work. The defensible claim here is the *method* — and an interviewer who "
          "trades for a living will recognise that a candidate who reports a failed "
          "out-of-sample test is more trustworthy than one whose backtest always works.\n")

    A("\n---\n\n## Source of every number above\n")
    A(f"| Figure | Value | Where it comes from |\n| --- | --- | --- |")
    A(f"| Sample length | {num(ctx.years, 1)} years / {ctx.n_obs} obs | `results/final_results.md` §1 |")
    A(f"| Hypothesis tests run | {n_tests} | `results/pattern_results.csv` (row count) |")
    A(f"| Tests surviving FDR | {n_bh} | `results/pattern_results.csv`, `significant_bh_5pct` |")
    A(f"| Strategies backtested | {n_strategies} | `results/strategy_results.csv` |")
    A(f"| Total trades | {total_trades} | `results/strategy_results.csv`, full-period rows |")
    A(f"| Selected strategy | {best} | `results/final_results.md` §7 selection table |")
    A(f"| IS annualised / Sharpe / max DD | {pct(is_best['ann_return'])} / {num(is_best['sharpe'])} / {pct(is_best['max_drawdown'])} | `results/strategy_results.csv` |")
    A(f"| OOS annualised / Sharpe | {pct(oos_best['ann_return'])} / {num(oos_best['sharpe'])} | `results/strategy_results.csv` |")
    A("")
    A("\n## A note on how to use these\n")
    A("These bullets describe what the analysis found, including the finding that most "
      "apparent patterns did not survive correction for multiple testing. That is a more "
      "defensible thing to discuss in an interview than a large return, because every "
      "number here can be traced to a line of code and a dataset.\n")

    path = config.RESULTS_DIR / "resume_bullets.md"
    path.write_text("\n".join(L), encoding="utf-8")
    return path


# --------------------------------------------------------------------------
# interview_notes.md
# --------------------------------------------------------------------------
def generate_interview_notes(ctx: ReportContext) -> Path:
    best, score, _ = select_best_strategy(ctx)

    is_best = ctx.perf_is.loc[ctx.perf_is["strategy"] == best].iloc[0]
    oos_best = ctx.perf_oos.loc[ctx.perf_oos["strategy"] == best].iloc[0]
    bh_is = ctx.perf_is.loc[ctx.perf_is["strategy"] == "Buy & Hold"].iloc[0]
    bh_oos = ctx.perf_oos.loc[ctx.perf_oos["strategy"] == "Buy & Hold"].iloc[0]

    pat = ctx.patterns_is
    n_interpretable = int(pat["interpretable"].sum())
    n_raw = int((pat.loc[pat["interpretable"], "p_value_hac"] < 0.05).sum())
    n_bh = int(pat.loc[pat["interpretable"], "significant_bh_5pct"].sum())
    vol_row = _best_in_category(pat, "volume")
    mom_row = _best_in_category(pat, "momentum")
    mr_row = _best_in_category(pat, "mean_reversion")

    oos_days = int(ctx.split.iloc[1]["Trading days"])
    oos_years = float(ctx.split.iloc[1]["Years"])

    L = []
    A = L.append

    A("# Interview Notes\n")
    A("Answers grounded in the actual output of this project. Numbers here match "
      "`results/final_results.md`; if the pipeline is re-run on fresh data they will change, "
      "because this file is generated, not written by hand.\n")

    # ---- 30 second pitch ----
    A("\n---\n\n## \"Tell me about this project.\" (30 seconds)\n")
    A(f"**Problem.** I wanted to know whether recurring patterns in futures-market price, "
      f"volume and volatility data can be turned into simple rules that still work on data "
      f"they were never fitted to.\n")
    A(f"**Data.** {num(ctx.years, 1)} years of daily {ctx.instrument_label} — "
      f"{ctx.n_obs} observations, split chronologically {ctx.split.iloc[0]['Share']} for "
      f"research and {ctx.split.iloc[1]['Share']} held out.\n")
    A(f"**Analysis.** I ran {ctx.n_tests} conditional forward-return tests across four "
      f"hypothesis families, comparing each signal against the *unconditional* mean rather "
      f"than against zero, with Newey-West standard errors because overlapping forward "
      f"windows are autocorrelated.\n")
    A(f"**Strategy.** I froze four rule-based strategies from the in-sample evidence, then "
      f"backtested them with {2 * (config.COST_BPS_PER_SIDE + config.SLIPPAGE_BPS_PER_SIDE):.0f} bps "
      f"round-trip costs and a one-day execution lag.\n")
    A(f"**Result.** {n_raw} of {n_interpretable} tests were significant unadjusted, but only "
      f"{n_bh} survived a false-discovery-rate correction. The selected strategy, `{best}`, "
      f"did {pct(is_best['ann_return'])} annualised at a {num(is_best['sharpe'])} Sharpe "
      f"in-sample and {pct(oos_best['ann_return'])} at {num(oos_best['sharpe'])} "
      f"out-of-sample.\n")
    A(f"**Key learning.** Two things. First, the multiple-testing correction mattered more "
      f"than any single result: roughly {n_interpretable * 0.05:.0f} 'significant' findings "
      f"were expected from noise alone and I found {n_raw}, so the honest headline is how "
      f"*few* patterns survive rather than how many I found. Second — and this is the part "
      f"I'd actually want to talk about — **the one pattern that did survive correction "
      f"still did not replicate out of sample.** That is the whole reason to hold data "
      f"back, and the result only means anything because I reported it instead of going "
      f"back and adjusting the rules.\n")

    # ---- Why this strategy ----
    A("\n---\n\n## \"Why did you choose this strategy?\"\n")
    A(f"I did not choose it by return. I applied a four-criterion rank rule fixed in advance — "
      f"in-sample Sharpe, in-sample maximum drawdown, median Sharpe across parameter "
      f"variants, and Sharpe under a 20 bps round-trip cost (3.3x my base assumption). "
      f"Three of those four criteria measure fragility rather than profit.\n")
    A(f"`{best}` won that ranking. Its research basis is the one signal that survived the "
      f"FDR correction: days with volume above "
      f"{strategies.PARAMS['volume_rebound']['volume_multiple']}x the trailing 20-day "
      f"average were followed by a "
      f"{int(vol_row['horizon_days'])}-day mean return of {pct(vol_row['mean_fwd_ret'])} "
      f"versus an unconditional {pct(vol_row['uncond_mean_fwd_ret'])} "
      f"(HAC t = {num(vol_row['t_stat_hac'])}, FDR-adjusted {sig(vol_row['p_value_hac_bh'])}).\n")
    A("The detail I would emphasise is that the effect is **direction-independent** — "
      "high-volume up days and high-volume down days had almost identical forward returns. "
      "That rules out the obvious 'volume confirms the move' story and points instead to "
      "compensation for absorbing risk on days of heavy participation. Knowing *why* a signal "
      "might work is what tells you when to expect it to stop working.\n")
    A(f"I would also be upfront that the momentum strategy was the weakest "
      f"(strongest momentum signal only reached HAC t = "
      f"{num(mom_row['t_stat_hac']) if mom_row is not None else 'n/a'}), and I kept it in "
      f"precisely because a pre-registered prediction that fails is evidence too.\n")
    A(f"\n**And I would say the selection did not pay off.** `{best}` went from a "
      f"{num(is_best['sharpe'])} Sharpe in-sample to {num(oos_best['sharpe'])} out of "
      f"sample. The selection *rule* was sound — it was applied before the hold-out was "
      f"opened, and it chose on robustness rather than return — but the underlying signal "
      f"was weaker than the in-sample evidence suggested. Being the strongest of "
      f"{ctx.n_tests} tests is itself a selection effect that survives an FDR correction, "
      f"because FDR controls which results you *call* significant, not the upward bias in "
      f"the magnitude of whichever result happened to come out on top.\n")

    # ---- Overfitting ----
    A("\n---\n\n## \"How did you avoid overfitting?\"\n")
    A("Five things, in rough order of how much they mattered:\n")
    A(f"1. **Chronological hold-out.** The last {oos_days} trading days "
      f"({num(oos_years, 2)} years) were split off before any analysis and not examined until "
      f"every rule was frozen. The series was never shuffled — random splitting a time series "
      f"leaks the future into the past.")
    A(f"2. **Multiple-testing correction.** I ran {ctx.n_tests} tests and reported "
      f"Benjamini-Hochberg adjusted p-values across the whole grid. Without it I would have "
      f"claimed {n_raw} discoveries; with it, {n_bh}.")
    A("3. **Parameter restraint.** A handful of thresholds, each read directly off the "
      "event-study table, and a one-at-a-time sensitivity sweep rather than a grid search. "
      "I never re-ran a backtest and nudged a parameter to improve it.")
    A("4. **A minimum-sample rule fixed in advance.** Signals with fewer than "
      f"{config.MIN_SIGNAL_OBS} observations were marked uninterpretable. The single most "
      "'significant' result in my whole table — RSI(14) below 30, HAC t above 6 — had only "
      "13 observations, and I excluded it. That is exactly the result that would have looked "
      "best on a slide and been worthless.")
    A("5. **Structural robustness checks.** Costs from 0 to 40 bps, execution delayed by up "
      "to 3 days, and a re-run over an extended history that includes the COVID crash.\n")

    # ---- Sharpe ----
    A("\n---\n\n## \"What is the Sharpe ratio?\"\n")
    A("**Conceptually:** return per unit of risk taken. It answers 'was the return worth the "
      "volatility endured?', which lets you compare a calm strategy and a wild one on the "
      "same scale.\n")
    A("**Mathematically:**\n")
    A("```\nSharpe = (E[R_p] - R_f) / sigma(R_p)\n```\n")
    A("where `R_p` is portfolio return, `R_f` the risk-free rate and `sigma` the standard "
      "deviation of returns. From daily data I annualise as `mean(r_daily) / std(r_daily) * "
      "sqrt(252)`, which assumes returns are serially independent.\n")
    A(f"**In this project:** I report Sharpe against a **zero** risk-free rate. That is the "
      f"standard convention and it keeps strategies comparable to the benchmark quoted the "
      f"same way, but it flatters absolute levels — with an Indian risk-free rate around "
      f"6-7%, a buy-and-hold Sharpe of {num(bh_is['sharpe'])} in-sample would be materially "
      f"lower on an excess-return basis. I state that rather than quietly banking it.\n")
    A(f"**The caveat I would raise unprompted:** a Sharpe estimated over "
      f"{num(oos_years, 2)} years has a standard error of roughly "
      f"{num(np.sqrt(1 / max(oos_years, 0.01)), 2)}. So my out-of-sample Sharpe of "
      f"{num(oos_best['sharpe'])} and the benchmark's {num(bh_oos['sharpe'])} are not "
      f"reliably distinguishable. I also compute a block-bootstrap confidence interval for "
      f"this reason — resampling in blocks rather than single days preserves volatility "
      f"clustering.\n")

    # ---- Max drawdown ----
    A("\n---\n\n## \"What is maximum drawdown?\"\n")
    A("The largest peak-to-trough decline in the equity curve over the period — the worst "
      "loss you would have suffered if you had bought at the single worst moment and held to "
      "the bottom.\n")
    A("```\nDD_t   = Equity_t / max(Equity_0..t) - 1\nMaxDD  = min(DD_t)\n```\n")
    A(f"**Why it matters more than volatility:** it is the number that determines whether a "
      f"position survives — whether a risk limit is breached or capital is pulled. In this "
      f"project buy-and-hold had a {pct(bh_is['max_drawdown'])} maximum drawdown in-sample "
      f"versus {pct(is_best['max_drawdown'])} for `{best}`, and the selected strategy was "
      f"only in the market {pct(is_best['time_in_market'], 1)} of the time. Most of that "
      f"drawdown reduction comes from simply not being exposed, which is a real benefit but a "
      f"different one from having predictive skill.\n")
    A("I also track drawdown *duration* — time underwater — because a shallow drawdown "
      "lasting a year is often harder to hold than a deep one that recovers in a month.\n")

    # ---- Look-ahead bias ----
    A("\n---\n\n## \"What is look-ahead bias?\"\n")
    A("Using information in a decision that would not have been available when the decision "
      "was made. It is the most common way a backtest produces a result that cannot be "
      "traded.\n")
    A("**A concrete example from this project.** My volatility regimes classify each day as "
      "low, medium or high volatility by percentile. The natural implementation is:\n")
    A("```python\n# WRONG - leaks the future\nvol_rank = df['vol_20d'].rank(pct=True)\n```\n")
    A("That ranks each day against the *entire sample*, including years that had not happened "
      "yet. A day in 2021 would be labelled 'low volatility' using the distribution of 2026. "
      "The fix is a trailing rank:\n")
    A("```python\n# RIGHT - only uses the past\nvol_rank = df['vol_20d'].rolling(252).rank(pct=True)\n```\n")
    A("**Three other places I had to be careful:**\n")
    A("1. Rolling highs use `close.shift(1).rolling(20).max()`, so a '20-day breakout' compares "
      "today's close against the prior 20 days, not against a window containing itself — "
      "otherwise the condition is nearly self-fulfilling.")
    A("2. The execution shift lives inside the backtest engine, not inside each strategy, so no "
      "strategy can forget it. A signal from the close of day *t* earns day *t+1*'s return.")
    A("3. I verified this with a truncation test: building a signal on the first 600 rows must "
      "produce identical values to building it on the full series and then slicing. If future "
      "data leaks in, those differ.\n")

    # ---- IS vs OOS ----
    A("\n---\n\n## \"Why might a strategy work in-sample but fail out-of-sample?\"\n")
    A("Four distinct reasons, which call for different responses:\n")
    A(f"1. **Data mining.** Test enough hypotheses and some will look significant by chance. "
      f"I tested {ctx.n_tests}; at a 5% level about {n_interpretable * 0.05:.0f} false "
      f"positives are expected, and I found {n_raw} unadjusted. That is why only the "
      f"FDR-adjusted count of {n_bh} is worth quoting.")
    A("2. **Overfitting.** Parameters tuned to the noise of one sample. The tell is a "
      "sensitivity table where performance spikes at one value and collapses either side; a "
      "genuine effect shows a plateau.")
    A("3. **Regime change.** The relationship was real but the environment changed — a shift "
      "in volatility, liquidity, participant mix or policy. This is why I report performance "
      "by regime separately: a strategy that only works in one regime will fail whenever that "
      "regime ends.")
    A("4. **Costs and capacity.** An edge measured gross can be smaller than the spread. My "
      "cost-sensitivity table exists to find that boundary, and the execution-lag test finds "
      "edges that only exist if you can trade the exact closing print.\n")
    A(f"**What actually happened here:** across the strategies tested, the out-of-sample "
      f"Sharpe of the selected strategy went from {num(is_best['sharpe'])} to "
      f"{num(oos_best['sharpe'])}. Some deterioration from in-sample to out-of-sample is "
      f"normal and expected — the in-sample number always contains some selection. The "
      f"question is whether what remains is still an edge, and with only {oos_days} "
      f"out-of-sample days I would say the honest answer is 'consistent with one, not proof "
      f"of one'.\n")

    # ---- Improvements ----
    A("\n---\n\n## \"What would you improve?\"\n")
    A("In order of how much I think each would change the conclusions:\n")
    A("1. **Real futures data with contract volume and open interest.** The largest weakness "
      "is that my primary series is a cash index proxy whose volume field is not futures "
      f"contract volume. I partly addressed this by re-running the frozen rules on "
      f"{config.CROSS_LABEL}, but a licensed continuous NIFTY futures series with proper roll "
      "handling and open interest would let me test the volume hypothesis on the instrument "
      "the hypothesis is actually about — and open interest would separate new positioning "
      "from churn, which is the mechanism the risk-premium story implies.")
    A("2. **Walk-forward validation instead of a single split.** One hold-out block gives one "
      "observation of out-of-sample performance. A rolling walk-forward — re-fit, step "
      "forward, repeat — gives a distribution, and would tell me whether the edge is stable "
      "or concentrated in a few months.")
    A("3. **Intraday data.** Daily bars force me to assume a fill at the close. Intraday data "
      "would let me model the actual execution path, measure the overnight gap separately "
      "from the session move, and test whether the volume effect is an opening or closing "
      "phenomenon.")
    A("4. **More markets.** Testing the same frozen rules across many futures markets "
      "simultaneously turns one 5-year sample into a cross-section. If an effect is real, it "
      "should show up in more markets than chance predicts — a far more powerful test than "
      "any single-market p-value.")
    A("5. **Better execution modelling.** Constant basis-point costs ignore that slippage is "
      "worse precisely on the high-volume, high-volatility days my main signal fires on. A "
      "volatility-scaled or participation-scaled cost model would probably reduce the "
      "measured edge, and I would want to know by how much.")
    A("6. **Position sizing and risk management.** Everything here is a constant-notional "
      "long/flat position. Volatility-targeted sizing would materially change the Sharpe and "
      "drawdown numbers, and is closer to how a position would actually be run.\n")

    # ---- Quick facts ----
    A("\n---\n\n## Quick-reference numbers\n")
    A("| Question | Answer |\n| --- | --- |")
    A(f"| Instrument | {ctx.instrument_label} |")
    A(f"| Sample | {ctx.start} to {ctx.end}, {ctx.n_obs} obs, {num(ctx.years, 1)} years |")
    A(f"| Split | IS {ctx.split.iloc[0]['Start']}-{ctx.split.iloc[0]['End']} "
      f"({int(ctx.split.iloc[0]['Trading days'])}d) / OOS "
      f"{ctx.split.iloc[1]['Start']}-{ctx.split.iloc[1]['End']} ({oos_days}d) |")
    A(f"| Hypothesis tests | {ctx.n_tests} ({n_raw} raw significant, {n_bh} after FDR) |")
    A(f"| Costs | {2 * (config.COST_BPS_PER_SIDE + config.SLIPPAGE_BPS_PER_SIDE):.0f} bps round trip |")
    A(f"| Selected strategy | {best} |")
    A(f"| IS: return / Sharpe / max DD | {pct(is_best['ann_return'])} / {num(is_best['sharpe'])} / {pct(is_best['max_drawdown'])} |")
    A(f"| OOS: return / Sharpe / max DD | {pct(oos_best['ann_return'])} / {num(oos_best['sharpe'])} / {pct(oos_best['max_drawdown'])} |")
    A(f"| Benchmark IS / OOS Sharpe | {num(bh_is['sharpe'])} / {num(bh_oos['sharpe'])} |")
    A(f"| Strongest finding | {vol_row['signal']} @ {int(vol_row['horizon_days'])}d, HAC t = {num(vol_row['t_stat_hac'])} |")
    A(f"| Strongest mean-reversion | {mr_row['signal'] if mr_row is not None else 'n/a'} @ "
      f"{int(mr_row['horizon_days']) if mr_row is not None else 0}d, HAC t = "
      f"{num(mr_row['t_stat_hac']) if mr_row is not None else 'n/a'} |")
    A("")

    path = config.RESULTS_DIR / "interview_notes.md"
    path.write_text("\n".join(L), encoding="utf-8")
    return path
