import numpy as np
import pandas as pd
from xgboost import XGBClassifier

from classifiers.dataset import add_basic_features, add_macro_features, load_dataset
from common.config import DATA_DIR, PROCESSED_DIR, tickers_for

# data side of the dashboard, kept out of app.py so it can be tested


def load_model(group="all"): # model saved by train_xgb
    model = XGBClassifier()
    model.load_model(DATA_DIR / "models" / f"xgb_g{group}.json")
    return model


def score_setups(setups, model, feats): # adds prob col, same features as training
    d = add_basic_features(setups)
    missing = [f for f in feats if f not in d.columns]
    if missing:
        raise ValueError(f"missing features {missing}, model was trained w/ cols these setups dont have")
    d["prob"] = model.predict_proba(d[feats].to_numpy(dtype=float))[:,1]
    return d


def pending_setups(group="all"): # setups w/ no label yet = trade still open or not entered
    s = pd.read_parquet(PROCESSED_DIR / f"setups_g{group}.parquet")
    s =s[s["label"].isna()].copy()
    return add_macro_features(s, group).sort_values("signal_time", ascending=False).reset_index(drop=True)


def test_predictions(group="all"): # held out test set w/ probs from train_xgb
    return pd.read_parquet(PROCESSED_DIR / f"xgb_test_preds_g{group}.parquet")


def last_bar(group="all"):  # newest bar build_setups saw, signal or exit
    s = pd.read_parquet(PROCESSED_DIR / f"setups_g{group}.parquet", columns=["signal_bar_end", "exit_time"])
    return max(pd.to_datetime(s["signal_bar_end"]).max(), pd.to_datetime(s["exit_time"]).max())


def bdays_old(t,now): # trading days b/t last bar + now, ignores holidays
    return max(len(pd.bdate_range(t.tz_localize(None).normalize(), now.tz_localize(None).normalize()))-1, 0)


def missing_files(group="all"): # files needed + cmd that makes each
    need = {DATA_DIR / "models" / f"xgb_g{group}.json": f"python -m scripts.train_xgb --group {group}",
             PROCESSED_DIR / f"xgb_test_preds_g{group}.parquet": f"python -m scripts.train_xgb --group {group}",
            PROCESSED_DIR / f"xgb_results_g{group}.json": f"python -m scripts.train_xgb --group {group}",
            PROCESSED_DIR / f"setups_g{group}.parquet" : f"python -m scripts.build_setups --group {group}"}
    return [(p.name, cmd) for p, cmd in need.items() if not p.exists()]


DETAIL_COLS = ["barrier", "bars_held", "entry_time", "entry_price", "stop", "target", "exit_time", "exit_price"]


def test_details(test, feats, group="all"):
    # trade details + feature values for each test setup, for the per-setup breakdown
    d = load_dataset(group)
    cols = ["setup_id"] + DETAIL_COLS + [f for f in feats if f in d.columns]
    return test.merge(d[cols], on="setup_id", how="left")


def filter_setups(t, threshold, tickers=None, outcomes=None, exits=None, picked=None):
    # empty / None filter = keep everything
    keep = pd.Series(True, index=t.index)
    if tickers:
        keep &= t["ticker"].isin(tickers)
    if outcomes:
        keep &= t["label"].map({1: "Win", 0: "Loss"}).isin(outcomes)
    if exits:
        keep &= t["barrier"].isin(exits)
    if picked is not None:
        keep &= (t["prob"] >= threshold) == picked
    return t[keep]


def feature_breakdown(row, t, feats):
    # one setups features vs every test setup, pct = share of test setups w/ a lower value
    out = []
    for f in feats:
        col = t[f].dropna()
        v = row[f]
        pct = float((col < v).mean()) if len(col) and pd.notna(v) else np.nan
        out.append({"feature": f, "value": v, "test_median": col.median() if len(col) else np.nan, "percentile": pct})
    return pd.DataFrame(out)


def in_group(df, group): # filter to one ticker group, all = no filter
    if str(group) == "all":
        return df
    return df[df["ticker"].isin(tickers_for(group))]


def at_threshold(test, threshold): # what you get if you only take setups w/ prob >= threshold
    picked = test[test["prob"] >= threshold]
    n = len(picked)
    return {"setups": len(test), "picked": n,
            "win_rate_all": float(test["label"].mean()) if len(test) else np.nan,
            "win_rate_picked": float(picked["label"].mean()) if n else np.nan,  # = precision
            "avg_r_all": float(test["ret_R"].mean()) if len(test) else np.nan,
            "avg_r_picked": float(picked["ret_R"].mean()) if n else np.nan}
