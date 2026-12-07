import argparse
import json
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from backtest.baselines import buy_and_hold, equal_weight_hold, unfiltered_detector
from common.config import PROCESSED_DIR, load_yaml, tickers_for
from data_collection.ohlcv import TZ
from scripts.run_baselines import closes_for

# wk10 backtest for one group over the xgb test window
# uses the all tickers model, preds just filtered to the group
# trades from labeler, no position cap yet
# python -m scripts.group_results --group 1


def class_stats(t,thr): # same metrics as train_xgb, group rows only
    picked = t[t["prob"] >= thr]
    y = t["label"].astype(int)
    two = y.nunique()>1 # auc undef w/ one class
    tp = int((picked["label"] == 1).sum())
    fp = len(picked)-tp
    pos, neg = int(y.sum()), int((y == 0).sum())
    return {
        "setups": len(t),
        "base_rate": round(float(y.mean()),3),
        "roc_auc": round(float(roc_auc_score(y, t["prob"])), 3) if two else np.nan,
        "pr_auc": round(float(average_precision_score(y, t["prob"])), 3) if two else np.nan,
        "picked": len(picked),
        "precision": round(tp / len(picked), 3) if len(picked) else np.nan,
        "recall": round(tp/pos, 3) if pos else np.nan,
        "tss": round(tp / pos - fp / neg, 3) if pos and neg else np.nan, #recall - false pos rate
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", default="1", help="1, 2 or 3")
    ap.add_argument("--risk", type=float, default=0.01, help = "fraction of acct risked per trade (1R)")
    args = ap.parse_args()
    g=args.group

    p = PROCESSED_DIR / "xgb_test_preds_gall.parquet"
    if not p.exists():
        raise SystemExit("no xgb_test_preds_gall.parquet, run python -m scripts.train_xgb --group all")
    preds = pd.read_parquet(p)
    pt = pd.to_datetime(preds["signal_time"]).dt.tz_localize(None)
    start, end = pt.min().normalize(), pt.max().normalize()  # whole test window not just the groups setups

    tickers = tickers_for(g)
    preds = preds[preds["ticker"].isin(tickers)]
    setups = pd.read_parquet(PROCESSED_DIR / f"setups_g{g}.parquet")
    test = setups[setups["setup_id"].isin(preds["setup_id"])]
    thr = load_yaml( "model.yaml")["threshold"]
    picked = test[test["setup_id"].isin(preds.loc[preds["prob"] >= thr, "setup_id"])]
    print(f"group {g}, window {start:%Y-%m-%d} to {end:%Y-%m-%d}, {len(test)} test setups, risk {args.risk:.1%} per trade\n")

    now = pd.Timestamp.now(tz=TZ)
    rows ={}

    for b, c in closes_for(load_yaml("tickers.yaml")["benchmarks"], now).items():
        rows[f"buy_hold_{b}"] = buy_and_hold(c, start, end)
    rows[f"buy_hold_eqw_g{g}"] = equal_weight_hold(closes_for(tickers, now), start, end)
    rows["detector_unfiltered"] = unfiltered_detector(test, start, end, args.risk)
    rows[f"detector_xgb_p>={thr}"] = unfiltered_detector(picked, start, end, args.risk) if len(picked) else {"trades": 0}
    table = pd.DataFrame(rows)

    stats = class_stats(preds, thr)
    print(table.to_string())
    print("\n" + "\n".join(f"{k}: {v}" for k, v in stats.items()))

    table.to_csv(PROCESSED_DIR / f"group_results_g{g}.csv")
    with open(PROCESSED_DIR / f"group_results_g{g}.json", "w", encoding="utf-8") as f:
        json.dump({"group": g, "start": f"{start:%Y-%m-%d}", "end": f"{end:%Y-%m-%d}", "threshold": thr,
                   "classification": stats}, f, indent=2)
    print(f"\nsaved group_results_g{g}.csv + .json to {PROCESSED_DIR}")
    print("total_return/cagr/max_dd are fractions (0.12 = 12%). R_ rows are in R, only for detector rows")


if __name__ == "__main__":
    main()
