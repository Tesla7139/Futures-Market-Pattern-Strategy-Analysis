# Interview Notes

Answers grounded in the actual output of this project. Numbers here match `results/final_results.md`; if the pipeline is re-run on fresh data they will change, because this file is generated, not written by hand.


---

## "Tell me about this project." (30 seconds)

**Problem.** I wanted to know whether recurring patterns in futures-market price, volume and volatility data can be turned into simple rules that still work on data they were never fitted to.

**Data.** 5.5 years of daily NIFTY 50 Index (cash proxy for NIFTY 50 futures) — 1387 observations, split chronologically 75.0% for research and 25.0% held out.

**Analysis.** I ran 180 conditional forward-return tests across four hypothesis families, comparing each signal against the *unconditional* mean rather than against zero, with Newey-West standard errors because overlapping forward windows are autocorrelated.

**Strategy.** I froze four rule-based strategies from the in-sample evidence, then backtested them with 6 bps round-trip costs and a one-day execution lag.

**Result.** 17 of 164 tests were significant unadjusted, but only 1 survived a false-discovery-rate correction. The selected strategy, `S4_Volume_Rebound`, did 13.35% annualised at a 1.54 Sharpe in-sample and 0.52% at 0.10 out-of-sample.

**Key learning.** Two things. First, the multiple-testing correction mattered more than any single result: roughly 8 'significant' findings were expected from noise alone and I found 17, so the honest headline is how *few* patterns survive rather than how many I found. Second — and this is the part I'd actually want to talk about — **the one pattern that did survive correction still did not replicate out of sample.** That is the whole reason to hold data back, and the result only means anything because I reported it instead of going back and adjusting the rules.


---

## "Why did you choose this strategy?"

I did not choose it by return. I applied a four-criterion rank rule fixed in advance — in-sample Sharpe, in-sample maximum drawdown, median Sharpe across parameter variants, and Sharpe under a 20 bps round-trip cost (3.3x my base assumption). Three of those four criteria measure fragility rather than profit.

`S4_Volume_Rebound` won that ranking. Its research basis is the one signal that survived the FDR correction: days with volume above 1.5x the trailing 20-day average were followed by a 10-day mean return of 2.16% versus an unconditional 0.51% (HAC t = 3.38, FDR-adjusted p = 0.032).

The detail I would emphasise is that the effect is **direction-independent** — high-volume up days and high-volume down days had almost identical forward returns. That rules out the obvious 'volume confirms the move' story and points instead to compensation for absorbing risk on days of heavy participation. Knowing *why* a signal might work is what tells you when to expect it to stop working.

I would also be upfront that the momentum strategy was the weakest (strongest momentum signal only reached HAC t = 2.14), and I kept it in precisely because a pre-registered prediction that fails is evidence too.


**And I would say the selection did not pay off.** `S4_Volume_Rebound` went from a 1.54 Sharpe in-sample to 0.10 out of sample. The selection *rule* was sound — it was applied before the hold-out was opened, and it chose on robustness rather than return — but the underlying signal was weaker than the in-sample evidence suggested. Being the strongest of 180 tests is itself a selection effect that survives an FDR correction, because FDR controls which results you *call* significant, not the upward bias in the magnitude of whichever result happened to come out on top.


---

## "How did you avoid overfitting?"

Five things, in rough order of how much they mattered:

1. **Chronological hold-out.** The last 347 trading days (1.38 years) were split off before any analysis and not examined until every rule was frozen. The series was never shuffled — random splitting a time series leaks the future into the past.
2. **Multiple-testing correction.** I ran 180 tests and reported Benjamini-Hochberg adjusted p-values across the whole grid. Without it I would have claimed 17 discoveries; with it, 1.
3. **Parameter restraint.** A handful of thresholds, each read directly off the event-study table, and a one-at-a-time sensitivity sweep rather than a grid search. I never re-ran a backtest and nudged a parameter to improve it.
4. **A minimum-sample rule fixed in advance.** Signals with fewer than 30 observations were marked uninterpretable. The single most 'significant' result in my whole table — RSI(14) below 30, HAC t above 6 — had only 13 observations, and I excluded it. That is exactly the result that would have looked best on a slide and been worthless.
5. **Structural robustness checks.** Costs from 0 to 40 bps, execution delayed by up to 3 days, and a re-run over an extended history that includes the COVID crash.


---

## "What is the Sharpe ratio?"

**Conceptually:** return per unit of risk taken. It answers 'was the return worth the volatility endured?', which lets you compare a calm strategy and a wild one on the same scale.

**Mathematically:**

```
Sharpe = (E[R_p] - R_f) / sigma(R_p)
```

where `R_p` is portfolio return, `R_f` the risk-free rate and `sigma` the standard deviation of returns. From daily data I annualise as `mean(r_daily) / std(r_daily) * sqrt(252)`, which assumes returns are serially independent.

**In this project:** I report Sharpe against a **zero** risk-free rate. That is the standard convention and it keeps strategies comparable to the benchmark quoted the same way, but it flatters absolute levels — with an Indian risk-free rate around 6-7%, a buy-and-hold Sharpe of 0.89 in-sample would be materially lower on an excess-return basis. I state that rather than quietly banking it.

**The caveat I would raise unprompted:** a Sharpe estimated over 1.38 years has a standard error of roughly 0.85. So my out-of-sample Sharpe of 0.10 and the benchmark's 0.40 are not reliably distinguishable. I also compute a block-bootstrap confidence interval for this reason — resampling in blocks rather than single days preserves volatility clustering.


---

## "What is maximum drawdown?"

The largest peak-to-trough decline in the equity curve over the period — the worst loss you would have suffered if you had bought at the single worst moment and held to the bottom.

```
DD_t   = Equity_t / max(Equity_0..t) - 1
MaxDD  = min(DD_t)
```

**Why it matters more than volatility:** it is the number that determines whether a position survives — whether a risk limit is breached or capital is pulled. In this project buy-and-hold had a -17.23% maximum drawdown in-sample versus -5.93% for `S4_Volume_Rebound`, and the selected strategy was only in the market 31.4% of the time. Most of that drawdown reduction comes from simply not being exposed, which is a real benefit but a different one from having predictive skill.

I also track drawdown *duration* — time underwater — because a shallow drawdown lasting a year is often harder to hold than a deep one that recovers in a month.


---

## "What is look-ahead bias?"

Using information in a decision that would not have been available when the decision was made. It is the most common way a backtest produces a result that cannot be traded.

**A concrete example from this project.** My volatility regimes classify each day as low, medium or high volatility by percentile. The natural implementation is:

```python
# WRONG - leaks the future
vol_rank = df['vol_20d'].rank(pct=True)
```

That ranks each day against the *entire sample*, including years that had not happened yet. A day in 2021 would be labelled 'low volatility' using the distribution of 2026. The fix is a trailing rank:

```python
# RIGHT - only uses the past
vol_rank = df['vol_20d'].rolling(252).rank(pct=True)
```

**Three other places I had to be careful:**

1. Rolling highs use `close.shift(1).rolling(20).max()`, so a '20-day breakout' compares today's close against the prior 20 days, not against a window containing itself — otherwise the condition is nearly self-fulfilling.
2. The execution shift lives inside the backtest engine, not inside each strategy, so no strategy can forget it. A signal from the close of day *t* earns day *t+1*'s return.
3. I verified this with a truncation test: building a signal on the first 600 rows must produce identical values to building it on the full series and then slicing. If future data leaks in, those differ.


---

## "Why might a strategy work in-sample but fail out-of-sample?"

Four distinct reasons, which call for different responses:

1. **Data mining.** Test enough hypotheses and some will look significant by chance. I tested 180; at a 5% level about 8 false positives are expected, and I found 17 unadjusted. That is why only the FDR-adjusted count of 1 is worth quoting.
2. **Overfitting.** Parameters tuned to the noise of one sample. The tell is a sensitivity table where performance spikes at one value and collapses either side; a genuine effect shows a plateau.
3. **Regime change.** The relationship was real but the environment changed — a shift in volatility, liquidity, participant mix or policy. This is why I report performance by regime separately: a strategy that only works in one regime will fail whenever that regime ends.
4. **Costs and capacity.** An edge measured gross can be smaller than the spread. My cost-sensitivity table exists to find that boundary, and the execution-lag test finds edges that only exist if you can trade the exact closing print.

**What actually happened here:** across the strategies tested, the out-of-sample Sharpe of the selected strategy went from 1.54 to 0.10. Some deterioration from in-sample to out-of-sample is normal and expected — the in-sample number always contains some selection. The question is whether what remains is still an edge, and with only 347 out-of-sample days I would say the honest answer is 'consistent with one, not proof of one'.


---

## "What would you improve?"

In order of how much I think each would change the conclusions:

1. **Real futures data with contract volume and open interest.** The largest weakness is that my primary series is a cash index proxy whose volume field is not futures contract volume. I partly addressed this by re-running the frozen rules on E-mini S&P 500 continuous front-month futures, but a licensed continuous NIFTY futures series with proper roll handling and open interest would let me test the volume hypothesis on the instrument the hypothesis is actually about — and open interest would separate new positioning from churn, which is the mechanism the risk-premium story implies.
2. **Walk-forward validation instead of a single split.** One hold-out block gives one observation of out-of-sample performance. A rolling walk-forward — re-fit, step forward, repeat — gives a distribution, and would tell me whether the edge is stable or concentrated in a few months.
3. **Intraday data.** Daily bars force me to assume a fill at the close. Intraday data would let me model the actual execution path, measure the overnight gap separately from the session move, and test whether the volume effect is an opening or closing phenomenon.
4. **More markets.** Testing the same frozen rules across many futures markets simultaneously turns one 5-year sample into a cross-section. If an effect is real, it should show up in more markets than chance predicts — a far more powerful test than any single-market p-value.
5. **Better execution modelling.** Constant basis-point costs ignore that slippage is worse precisely on the high-volume, high-volatility days my main signal fires on. A volatility-scaled or participation-scaled cost model would probably reduce the measured edge, and I would want to know by how much.
6. **Position sizing and risk management.** Everything here is a constant-notional long/flat position. Volatility-targeted sizing would materially change the Sharpe and drawdown numbers, and is closer to how a position would actually be run.


---

## Quick-reference numbers

| Question | Answer |
| --- | --- |
| Instrument | NIFTY 50 Index (cash proxy for NIFTY 50 futures) |
| Sample | 2021-01-01 to 2026-08-14, 1387 obs, 5.5 years |
| Split | IS 2021-01-01-2025-03-18 (1040d) / OOS 2025-03-19-2026-08-14 (347d) |
| Hypothesis tests | 180 (17 raw significant, 1 after FDR) |
| Costs | 6 bps round trip |
| Selected strategy | S4_Volume_Rebound |
| IS: return / Sharpe / max DD | 13.35% / 1.54 / -5.93% |
| OOS: return / Sharpe / max DD | 0.52% / 0.10 / -7.44% |
| Benchmark IS / OOS Sharpe | 0.89 / 0.40 |
| Strongest finding | volume_gt_1.5x_avg @ 10d, HAC t = 3.38 |
| Strongest mean-reversion | below_lower_bollinger @ 10d, HAC t = 2.97 |
