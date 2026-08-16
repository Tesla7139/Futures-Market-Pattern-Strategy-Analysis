# Resume Bullets

Generated from the executed pipeline. Every figure below appears in `results/final_results.md` and `results/strategy_results.csv`.


---

## Bullet 1 — research scope

- Analysed **5.5 years (1387 daily observations)** of NIFTY 50 Index (cash proxy for NIFTY 50 futures) data in Python (pandas/NumPy/SciPy/statsmodels), running **180 conditional forward-return tests** across momentum, mean-reversion, volume and volatility hypotheses with Newey-West standard errors; found that only **1 survived a false-discovery-rate correction** — a relative-volume signal whose 10-day forward return averaged 2.16% versus an unconditional 0.51% (HAC t = 3.38).


## Bullet 2 — strategy development and validation

- Built a vectorised, cost-aware backtesting engine (6 bps round-trip costs, one-day execution lag, block-bootstrap Sharpe intervals) and evaluated **4 rule-based strategies across 136 trades**; the strategy selected on in-sample criteria returned 13.35% annualised at a 1.54 Sharpe in-sample but **degraded to 0.10 on a held-out chronological block**, and reported the failure to replicate rather than re-tuning — demonstrating that the out-of-sample discipline was real and not decorative.


> **Why bullet 2 leads with the validation result rather than a return figure.** The in-sample numbers are genuine but they did not survive the hold-out test, so quoting them as headline performance would misrepresent the work. The defensible claim here is the *method* — and an interviewer who trades for a living will recognise that a candidate who reports a failed out-of-sample test is more trustworthy than one whose backtest always works.


---

## Source of every number above

| Figure | Value | Where it comes from |
| --- | --- | --- |
| Sample length | 5.5 years / 1387 obs | `results/final_results.md` §1 |
| Hypothesis tests run | 180 | `results/pattern_results.csv` (row count) |
| Tests surviving FDR | 1 | `results/pattern_results.csv`, `significant_bh_5pct` |
| Strategies backtested | 4 | `results/strategy_results.csv` |
| Total trades | 136 | `results/strategy_results.csv`, full-period rows |
| Selected strategy | S4_Volume_Rebound | `results/final_results.md` §7 selection table |
| IS annualised / Sharpe / max DD | 13.35% / 1.54 / -5.93% | `results/strategy_results.csv` |
| OOS annualised / Sharpe | 0.52% / 0.10 | `results/strategy_results.csv` |


## A note on how to use these

These bullets describe what the analysis found, including the finding that most apparent patterns did not survive correction for multiple testing. That is a more defensible thing to discuss in an interview than a large return, because every number here can be traced to a line of code and a dataset.
