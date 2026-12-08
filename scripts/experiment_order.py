import argparse
import numpy as np
import pandas as pd
from backtest.simulator import SimConfig, simulate
from common.config import PROCESSED_DIR, load_yaml
from data_collection.ohlcv import TZ
from scripts.run_backtest import load_closes, load_probs, load_universe, naive

# acct cant hold every setup, and w/o scores the simulator takes same time setups in ticker order
# so shuffle that order to see how much of the every setup return is luck
# python -m scripts.experiment_order   (run train_xgb first)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="test", choices=["test", "wf"], help="test set or walk forward preds")
    ap.add_argument("--runs", type=int, default=300)
    args = ap.parse_args()

    thr = load_yaml("model.yaml")["threshold"]
    preds = load_probs("xgb", args.source, "all", "gall_compare", "all")
    if preds is None:
        raise SystemExit("no xgb predictions found")
    setups = load_universe("all").merge(preds, on="setup_id")
    start = naive(setups["entry_time"]).min().normalize()
    end = naive(setups["exit_time"]).max().normalize()
    closes = load_closes(setups["ticker"], pd.Timestamp.now(tz=TZ))
    cfg = SimConfig() # default limits, no costs

    xgb = simulate(setups[setups["prob"] >= thr], cfg, closes, start, end).stats
    ticker_order = simulate(setups.drop(columns="prob"), cfg, closes, start, end).stats

    rng = np.random.default_rng(0)
    rows = []
    for i in range(args.runs):
        mixed = setups.assign(prob=rng.random(len(setups))) # prob only breaks ties here, so random prob = random order
        s = simulate(mixed, cfg, closes, start, end).stats
        rows.append({k: s[k] for k in ["total_return", "sharpe", "max_dd", "trades_taken"]})
    res = pd.DataFrame(rows)

    print(f"{len(setups)} setups, {args.runs} random orders, no costs\n")
    print(res.quantile([0.025, 0.5, 0.975]).round(3).to_string())
    print(f"\nevery setup in ticker order: {ticker_order['total_return']:.3f}")
    print(f"xgb picks: {xgb['total_return']:.3f}, beats {(res['total_return'] < xgb['total_return']).mean():.0%} of the random orders")
    out = PROCESSED_DIR / f"exp_order_{args.source}.csv"
    res.to_csv(out, index=False)
    print(f"saved to {out}")


if __name__ == "__main__":
    main()
