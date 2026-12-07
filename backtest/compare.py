import numpy as np
import pandas as pd

from classifiers.splits import walk_forward_folds
from classifiers.xgb import evaluate

# wk8 comparison table, split sizes and error tables for the final report

EXITS = {"tp": "target", "sl": "stop", "time": "time limit"}


def _split_row(name, d):
    return {"split": name, "setups": len(d),
            "start": f"{d['signal_time'].min():%Y-%m-%d}" if len(d) else "",
            "end": f"{d['signal_time'].max():%Y-%m-%d}" if len(d) else "",
            "win_rate": d["label"].mean() if len(d) else np.nan,
            **{f"{lab}_share": (d["barrier"] == k).mean() if len(d) else np.nan for k, lab in EXITS.items()}}


def split_table(df, test_ids, n_folds=4, embargo_days=3):
    # df = labeled setups sorted by signal_time, test_ids = setup_ids the models were tested on
    test = df[df["setup_id"].isin(test_ids)]
    start = test["signal_time"].min()
    # same purge as time_split, train trades closed before the embargo
    train = df[(df["signal_time"] < start) & (df["exit_time"] < start - pd.Timedelta(days=embargo_days))]
    train = train.reset_index(drop=True)
    rows = [_split_row("train", train)]
    # val folds are the walk forward folds used for tuning inside train
    for k, (tr, va) in enumerate(walk_forward_folds(train, n_folds, embargo_days), 1):
        rows.append({**_split_row(f"fold {k} val", train.iloc[va]), "fold_train": len(tr)})
    rows.append(_split_row("test", test))
    purged = df[(df["signal_time"] < start) & ~df["setup_id"].isin(train["setup_id"])]
    rows.append(_split_row("purged (embargo)", purged))
    return pd.DataFrame(rows).set_index("split")


def top_avg_r(t, frac=0.2):
    # avg R of the top frac of setups by score, nan if every score is the same (nothing to rank)
    if t["prob"].nunique() < 2:
        return np.nan
    k = max(int(round(len(t) * frac)), 1)
    return t.nlargest(k, "prob")["ret_R"].mean()


def model_row(t, thr=0.5, frac=0.2):
    # t = test setups w/ prob, label, ret_R
    res = evaluate(t["label"], t["prob"], thr)
    picked = t[t["prob"] >= thr]
    res["accuracy"] = float(((t["prob"] >= thr).astype(int) == t["label"]).mean())
    res["avg_r_picked"] = picked["ret_R"].mean() if len(picked) else np.nan
    res["profitable_picked"] = (picked["ret_R"] > 0).mean() if len(picked) else np.nan
    res[f"avg_r_top{int(frac * 100)}"] = top_avg_r(t, frac)
    return res


def comparison_table(models, thr=0.5, frac=0.2):
    # models = {name: test preds}, baselines built from the first one so all rows use the same setups
    base = next(iter(models.values()))
    rows = {}
    # majority vote = always predict loss, takes no trades
    rows["majority vote"] = model_row(base.assign(prob=0.0), thr, frac)
    # every setup = the unfiltered detector, takes every trade
    rows["every setup"] = model_row(base.assign(prob=1.0), thr, frac)
    for name, t in models.items():
        rows[name] = model_row(t, thr, frac)
    cols = ["n", "base_rate", "accuracy", "roc_auc", "pr_auc", "precision", "recall", "tss", "predicted_wins",
            "profitable_picked", "avg_r_picked", f"avg_r_top{int(frac * 100)}"]
    return pd.DataFrame(rows).T[cols]


def errors_by_exit(t, thr=0.5):
    # t = test preds merged w/ barrier
    g = t.assign(picked=t["prob"] >= thr, profitable=t["ret_R"] > 0).groupby("barrier")
    out = pd.DataFrame({"setups": g.size(), "label_win": g["label"].mean(), "profitable": g["profitable"].mean(),
                        "avg_r": g["ret_R"].mean(), "avg_score": g["prob"].mean(), "picked": g["picked"].mean()})
    return out.rename(index=EXITS)


def error_examples(t, n=5):
    # most confident mistakes: high score losses + low score wins
    cols = ["setup_id", "ticker", "signal_time", "prob", "label", "barrier", "ret_R"]
    hi = t[t["label"] == 0].nlargest(n, "prob")[cols].assign(kind="high score loss")
    lo = t[t["label"] == 1].nsmallest(n, "prob")[cols].assign(kind="low score win")
    out = pd.concat([hi, lo]).assign(barrier=lambda d: d["barrier"].map(EXITS))
    out["signal_time"] = pd.to_datetime(out["signal_time"]).dt.strftime("%Y-%m-%d %H:%M")
    return out
