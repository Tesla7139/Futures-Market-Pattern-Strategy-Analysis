"""
Verify that the numbers written into README.md match the generated results.

The README is the one document in this repository that is written by hand rather
than generated, which makes it the one place where a figure could drift out of
sync with the data after a re-run. This script closes that gap: it reads the
generated CSVs and asserts that each headline claim in the README is actually
what the pipeline produced.

    python verify_results.py

Exits non-zero if any check fails, so it can be wired into CI.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

PASS, FAIL = "PASS", "FAIL"
_results: list[tuple[str, str, str]] = []


def check(name: str, actual, expected, tol: float = 0.005) -> None:
    """Compare a computed value against the figure quoted in the README."""
    if isinstance(expected, (int, float)) and isinstance(actual, (int, float)):
        ok = abs(float(actual) - float(expected)) <= tol
        detail = f"computed {actual:.4f} vs README {expected:.4f}"
    else:
        ok = str(actual) == str(expected)
        detail = f"computed {actual!r} vs README {expected!r}"
    _results.append((PASS if ok else FAIL, name, detail))


def main() -> int:
    strat = pd.read_csv(ROOT / "results" / "strategy_results.csv")
    pat = pd.read_csv(ROOT / "results" / "pattern_results.csv")
    cross = pd.read_csv(ROOT / "results" / "cross_market_results.csv")
    readme = (ROOT / "README.md").read_text(encoding="utf-8")

    def s(strategy: str, period: str, col: str):
        row = strat[(strat["strategy"] == strategy) & (strat["period"] == period)]
        return float(row[col].iloc[0])

    def p(signal: str, horizon: int, col: str):
        row = pat[(pat["signal"] == signal) & (pat["horizon_days"] == horizon)]
        return float(row[col].iloc[0])

    print("=" * 78)
    print("VERIFYING README FIGURES AGAINST GENERATED RESULTS")
    print("=" * 78)

    # ---- Dataset ---------------------------------------------------------
    n_obs = int(s("Buy & Hold", "full", "n_days"))
    check("Observations (1,387)", n_obs, 1387, tol=0)
    check("In-sample days (1,040)", int(s("Buy & Hold", "in_sample", "n_days")), 1040, tol=0)
    check("Out-of-sample days (347)", int(s("Buy & Hold", "out_of_sample", "n_days")), 347, tol=0)
    check("Hypothesis tests (180)", len(pat), 180, tol=0)
    check("Interpretable tests (164)", int(pat["interpretable"].sum()), 164, tol=0)

    interp = pat[pat["interpretable"]]
    check("Raw significant (17)", int((interp["p_value_hac"] < 0.05).sum()), 17, tol=0)
    check("FDR survivors (1)", int(interp["significant_bh_5pct"].sum()), 1, tol=0)

    # ---- Pattern findings ------------------------------------------------
    check("volume_gt_1.5x @10d HAC t (3.38)", p("volume_gt_1.5x_avg", 10, "t_stat_hac"), 3.38)
    check("volume_gt_1.5x @10d mean fwd (2.16%)",
          p("volume_gt_1.5x_avg", 10, "mean_fwd_ret") * 100, 2.16, tol=0.01)
    check("volume_gt_1.5x @10d uncond (0.51%)",
          p("volume_gt_1.5x_avg", 10, "uncond_mean_fwd_ret") * 100, 0.51, tol=0.01)
    check("volume_gt_1.5x @10d pct positive (84.3%)",
          p("volume_gt_1.5x_avg", 10, "pct_positive") * 100, 84.3, tol=0.1)
    check("high_volume_up_day @10d (2.185%)",
          p("high_volume_up_day", 10, "mean_fwd_ret") * 100, 2.185, tol=0.01)
    check("high_volume_down_day @10d (2.146%)",
          p("high_volume_down_day", 10, "mean_fwd_ret") * 100, 2.146, tol=0.01)
    check("below_lower_bollinger @10d HAC t (2.97)",
          p("below_lower_bollinger", 10, "t_stat_hac"), 2.97)
    check("breakdown_20d_low @5d HAC t (2.14)", p("breakdown_20d_low", 5, "t_stat_hac"), 2.14)
    check("vol20_top_decile @10d HAC t (1.95)", p("vol20_top_decile", 10, "t_stat_hac"), 1.95)
    check("close_2pct_below_sma20 @1d HAC t (2.85)",
          p("close_2pct_below_sma20", 1, "t_stat_hac"), 2.85)
    check("close_2pct_above_sma20 @1d HAC t (0.78)",
          p("close_2pct_above_sma20", 1, "t_stat_hac"), 0.78)
    check("three_down_days @1d HAC t (-2.66)", p("three_down_days", 1, "t_stat_hac"), -2.66)
    check("rsi14_below_30 n (13, excluded)", int(p("rsi14_below_30", 1, "n_signals")), 13, tol=0)
    check("rsi14_below_30 flagged uninterpretable",
          bool(pat[(pat["signal"] == "rsi14_below_30")]["interpretable"].iloc[0]), False)

    # ---- In-sample performance ------------------------------------------
    for name, ret, shp, dd in [
        ("S4_Volume_Rebound", 13.35, 1.54, -5.93),
        ("S2_Mean_Reversion", 5.48, 0.86, -7.28),
        ("S1_Momentum_Breakout", 5.15, 0.68, -11.02),
        ("S3_Regime_Aware", 2.80, 0.43, -8.52),
        ("Buy & Hold", 12.54, 0.89, -17.23),
    ]:
        check(f"IS {name} ann. return ({ret}%)", s(name, "in_sample", "ann_return") * 100, ret, 0.01)
        check(f"IS {name} Sharpe ({shp})", s(name, "in_sample", "sharpe"), shp)
        check(f"IS {name} max DD ({dd}%)", s(name, "in_sample", "max_drawdown") * 100, dd, 0.01)

    # ---- Out-of-sample performance --------------------------------------
    for name, ret, shp in [
        ("S4_Volume_Rebound", 0.52, 0.10),
        ("S2_Mean_Reversion", 1.39, 0.22),
        ("S1_Momentum_Breakout", -5.32, -0.73),
        ("S3_Regime_Aware", -4.09, -0.48),
        ("Buy & Hold", 4.56, 0.40),
    ]:
        check(f"OOS {name} ann. return ({ret}%)",
              s(name, "out_of_sample", "ann_return") * 100, ret, 0.01)
        check(f"OOS {name} Sharpe ({shp})", s(name, "out_of_sample", "sharpe"), shp)

    # ---- The headline claims --------------------------------------------
    strategies_only = strat[
        (strat["period"] == "out_of_sample") & (strat["strategy"] != "Buy & Hold")
    ]
    bh_oos_sharpe = s("Buy & Hold", "out_of_sample", "sharpe")

    check("2 of 4 strategies lost money OOS",
          int((strategies_only["ann_return"] < 0).sum()), 2, tol=0)
    check("0 of 4 beat B&H risk-adjusted OOS",
          int((strategies_only["sharpe"] > bh_oos_sharpe).sum()), 0, tol=0)

    all_oos = strat[strat["period"] == "out_of_sample"]
    all_is = strat[strat["period"] == "in_sample"]
    merged = all_is.merge(all_oos, on="strategy", suffixes=("_is", "_oos"))
    check("5 of 5 series deteriorated OOS",
          int((merged["sharpe_oos"] < merged["sharpe_is"]).sum()), 5, tol=0)

    retention = s("S4_Volume_Rebound", "out_of_sample", "sharpe") / s(
        "S4_Volume_Rebound", "in_sample", "sharpe")
    check("S4 retained 7% of IS Sharpe", retention * 100, 7, tol=0.6)

    # ---- Cross-market ----------------------------------------------------
    check("Cross-market: rules applied to 4 strategies + benchmark",
          cross["strategy"].nunique(), 5, tol=0)

    # ---- Bootstrap interval quoted in the risk section -------------------
    check("B&H IS Sharpe CI low (-0.05)", s("Buy & Hold", "in_sample", "sharpe_ci95_low"), -0.05, 0.01)
    check("B&H IS Sharpe CI high (1.82)", s("Buy & Hold", "in_sample", "sharpe_ci95_high"), 1.82, 0.01)

    # ---- No fabricated numbers in the README ----------------------------
    # Any percentage in the README's performance tables must appear in the CSV.
    perf_block = re.search(
        r"### In-sample \(2021.*?### Strategy selection", readme, re.S)
    if perf_block:
        # Match magnitudes only: the README writes negatives with a typographic
        # minus (U+2212), which is not the ASCII hyphen the CSV would produce.
        quoted = set(re.findall(r"(\d+\.\d\d)%", perf_block.group(0)))
        available = set()
        for col in ("ann_return", "ann_volatility", "max_drawdown", "win_rate",
                    "time_in_market"):
            for v in strat[col].dropna():
                available.add(f"{v * 100:.2f}")
                available.add(f"{abs(v) * 100:.2f}")
        missing = {q for q in quoted if q not in available}
        _results.append((
            PASS if not missing else FAIL,
            "Every % in README performance tables traces to strategy_results.csv",
            "all matched" if not missing else f"unmatched: {sorted(missing)}",
        ))

    # ---- Report ----------------------------------------------------------
    failed = [r for r in _results if r[0] == FAIL]
    for status, name, detail in _results:
        marker = "  OK  " if status == PASS else " FAIL "
        print(f"[{marker}] {name:<52} {detail}")

    print("=" * 78)
    print(f"{len(_results) - len(failed)} passed, {len(failed)} failed, "
          f"{len(_results)} total")
    print("=" * 78)

    if failed:
        print("\nREADME.md is out of sync with results/. Update the README figures.")
        return 1
    print("\nEvery figure quoted in README.md matches the generated results.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
