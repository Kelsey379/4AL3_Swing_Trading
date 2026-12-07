import argparse
import copy
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import roc_auc_score
from xgboost import XGBClassifier

from classifiers import xgb
from classifiers.dataset import load_dataset
from classifiers.splits import time_split, walk_forward_folds
from common.config import PROCESSED_DIR, load_yaml
from features.macro_features import MACRO_FEATS
from scripts.experiment_earnings import EARN_DIR, EARN_FEATS, earnings_features

# EXPERIMENT: class weights + threshold (progress report plan), w/ and w/o earnings features
# only the train 80% is used to compare, w/ tuning redone inside each fold
# picks = top 25% or 50% of scores in each fold, bc scores move w/ the class weight
# winner = biggest avg R uplift over every setup, has to be > 0 in most folds
# not used in the final model, train_xgb is unchanged
# needs earnings dates first: python -m scripts.experiment_earnings --pull
# python -m scripts.experiment_weights
# python -m scripts.experiment_weights --test   <- also scores the winner + best train roc_auc combo on the test set

WEIGHTS = ["ratio", "sqrt", "none"]
RATES = [0.25, 0.5]


def feature_sets(base):
    no_macro = [f for f in base if f not in MACRO_FEATS]
    return {"current 21": base, "21 + earnings": base + EARN_FEATS, "no macro + earnings": no_macro + EARN_FEATS}


def use_weight(how): # swaps the win weight in classifiers.xgb for this run only
    def training(X, y, params, eval_set=None):
        ratio = int(np.sum(y == 0)) / max(int(np.sum(y == 1)), 1)
        w = {"ratio": ratio, "sqrt": float(np.sqrt(ratio)), "none": 1.0}[how]
        model = XGBClassifier(objective="binary:logistic", eval_metric="aucpr", scale_pos_weight=w,
                              random_state=xgb.SEED, n_jobs=1, **params)
        model.fit(X, y, eval_set=eval_set, verbose=False)
        return model
    xgb.training = training


def run_one(train, feats, how, mcfg):
    use_weight(how)
    return xgb.walk_forward_predict(train, feats, copy.deepcopy(mcfg), mcfg["split"]["n_folds"], 3, 150)


def boot_ci(f, n, reps=2000): # f(rows) -> number, resampled by row
    rng = np.random.default_rng(0)
    return np.nanpercentile([f(rng.integers(0, n, n)) for _ in range(reps)], [2.5, 97.5])


def score(p, rate):
    y, s, r = p["label"].to_numpy(), p["prob"].to_numpy(), p["ret_R"].to_numpy()
    top = (p.groupby("window")["prob"].rank(pct=True, ascending=False) <= rate).to_numpy()
    fold_lift = [r[w & top].mean() - r[w].mean() for w in (p["window"].to_numpy() == k for k in p["window"].unique())]
    auc_lo, auc_hi = boot_ci(lambda i: roc_auc_score(y[i], s[i]), len(y))
    lo, hi = boot_ci(lambda i: r[i][top[i]].mean() - r[i].mean(), len(y))
    return {"n": len(p), "roc_auc": roc_auc_score(y, s), "roc_lo": auc_lo, "roc_hi": auc_hi, "picks": int(top.sum()),
            "avg_R_picks": r[top].mean(), "avg_R_all": r.mean(), "uplift": r[top].mean() - r.mean(), "uplift_lo": lo,
            "uplift_hi": hi, "folds_up": int(np.sum(np.array(fold_lift) > 0)), "folds": len(fold_lift),
            "threshold": float(np.quantile(s, 1 - rate))}


def check_test(train, test, feats, how, thr, mcfg): # same steps as train_xgb
    use_weight(how)
    X, y = train[feats].to_numpy(dtype=float), train["label"].to_numpy()
    folds = walk_forward_folds(train, mcfg["split"]["n_folds"], mcfg["split"]["embargo_days"])
    best, _ = xgb.tune_model(X, y, folds, mcfg["xgb"], mcfg["grid"])
    prob = xgb.training(X, y, best).predict_proba(test[feats].to_numpy(dtype=float))[:, 1]
    yt, r = test["label"].to_numpy(), test["ret_R"].to_numpy()
    lo, hi = boot_ci(lambda i: roc_auc_score(yt[i], prob[i]), len(yt))
    pick = prob >= thr
    return {"n": len(yt), "roc_auc": roc_auc_score(yt, prob), "roc_lo": lo, "roc_hi": hi, "picks": int(pick.sum()),
            "avg_R_picks": r[pick].mean() if pick.any() else np.nan, "avg_R_all": r.mean()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", action="store_true")
    ap.add_argument("--jobs", type=int, default=9)
    args = ap.parse_args()

    mcfg = load_yaml("model.yaml")
    df = load_dataset("all")
    dates = pd.read_parquet(EARN_DIR / "earnings_dates.parquet")
    df = df.merge(earnings_features(df, dates), on="setup_id", how="left").sort_values("signal_time").reset_index(drop=True)
    tr, te = time_split(df, mcfg["split"]["test_frac"], mcfg["split"]["embargo_days"])
    train, test = df.iloc[tr].reset_index(drop=True), df.iloc[te].reset_index(drop=True)
    print(f"train {len(train)} setups, {train['signal_time'].min():%Y-%m-%d} to {train['signal_time'].max():%Y-%m-%d}")

    sets = feature_sets(mcfg["features"])
    combos = [(name, w) for name in sets for w in WEIGHTS]
    preds = Parallel(n_jobs=args.jobs)(delayed(run_one)(train, sets[name], w, mcfg) for name, w in combos)
    rows = []
    for (name, w), p in zip(combos, preds):
        p = p.merge(train[["setup_id", "label", "ret_R"]], on="setup_id")
        rows += [{"features": name, "weight": w, "pick_rate": rate, **score(p, rate)} for rate in RATES]
    res = pd.DataFrame(rows)
    res.to_csv(PROCESSED_DIR / "exp_weights_gall.csv", index=False)
    pd.set_option("display.width", 250)
    print("\n" + res.round(3).to_string(index=False))

    ok = res[res["folds_up"] > res["folds"] / 2]
    if ok.empty:
        print("\nno combo had a positive uplift in most folds")
        return
    picks = {"winner": ok.sort_values("uplift", ascending=False).iloc[0],
             "best train roc_auc": res.sort_values(["roc_auc", "uplift"], ascending=False).iloc[0]}
    out = []
    for why, c in picks.items():
        print(f"\n{why}: {c['features']}, weight {c['weight']}, top {c['pick_rate']:.0%} (threshold {c['threshold']:.3f}), train roc_auc {c['roc_auc']:.3f}")
        if args.test:
            t = check_test(train, test, sets[c["features"]], c["weight"], c["threshold"], mcfg)
            out.append({"combo": why, "features": c["features"], "weight": c["weight"], "threshold": c["threshold"], **t})
            print("  test: " + ", ".join(f"{k} {v:.3f}" if isinstance(v, float) else f"{k} {v}" for k, v in t.items()))
    if out:
        pd.DataFrame(out).to_csv(PROCESSED_DIR / "exp_weights_test_gall.csv", index=False)


if __name__ == "__main__":
    main()
