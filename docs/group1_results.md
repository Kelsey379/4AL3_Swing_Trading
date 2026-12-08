# Group 1 backtest results (tech/comms, 26 tickers)

Run with `python -m scripts.group_results --group 1` (needs train_xgb --group all first). The model is the one trained on every ticker. Its test predictions are filtered to group 1, so the dates match the main test set (2026-07-20 to 2026-11-27, about 90 trading days). Each trade risks 1% of the account. Trades come from the labeler: 1.5 ATR stop, 3 ATR target, 10 bar time limit, no cap on open positions.

## Test window

| | Return | Sharpe | Max DD | Trades |
|---|---|---|---|---|
| SPY hold | −2.1% | −0.24 | 11.3% | – |
| QQQ hold | −7.1% | −0.59 | 19.7% | – |
| Group 1 equal-wt hold | −2.7% | 0.00 | 27.3% | – |
| Unfiltered detector | −11.5% | −1.38 | 18.4% | 95 |
| XGBoost (p ≥ 0.5) | −7.8% | −1.90 | 9.7% | 26 |

| | Every setup | XGBoost picks |
|---|---|---|
| Avg R per trade | −0.12 | −0.31 |
| Total R | −11.3 | −7.9 |
| Hit target (label = 1) | 15.8% | 15.4% |
| Closed above entry (R > 0) | 40.0% | 34.6% |

Classification on the 95 group 1 test setups: ROC-AUC 0.515, PR-AUC 0.18 against a 15.8% base rate, precision 15.4%, recall 27%, TSS −0.01.

## Full history (every labeled setup, no model)

456 trades from 2025-02-10 to 2026-11-24: +0.20 R per trade, 47.6% closed above entry, +89.3 R total, Sharpe 1.78, max drawdown 23.9 R. That is +128% at 1% risk, against +55% for the group 1 equal-weight hold and +19% for SPY.

## Interpretation

- Group 1 had a bad test window. Taking every setup lost 11 R, while the same kind of setups made +0.20 R per trade over the full history. From July to November, 54% of the group's test setups hit the stop (47% across all groups), and only 15.8% reached the target (20.1% across all groups).
- The model lost less in total (−7.9 R vs −11.3 R) only because it took about a quarter of the trades. Its picks did worse on average (−0.31 vs −0.12 R), its precision (15.4%) is about the same as the base rate, and its ROC-AUC is 0.515, so its ranking within group 1 is no better than chance. With only 26 picks, the gap in avg R could also be noise.
- The lower drawdown (9.7% vs 18.4%) also comes from taking fewer trades.
- Neither the detector nor the model beat holding SPY, QQQ or the group 1 stocks in the test window.
- Group 1 drags the overall test result down. Group 3 (financials, energy, health) made +24 R over the same window, so the pooled +0.045 R per trade comes entirely from group 3.
- The full-history numbers are in sample for the detector rules, and there's no position cap (up to 15 open at once), so the +128% is an upper bound and not a real expected return.

These numbers do not use the trade simulation engine (backtest/simulator.py), which would add position limits and costs.
