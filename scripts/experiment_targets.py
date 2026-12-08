import argparse
import itertools
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier, XGBRegressor

from classifiers.dataset import load_dataset
from classifiers.splits import walk_forward_folds
from common.config import PROCESSED_DIR, load_yaml
from features.relative import REL_FEATS

# EXPERIMENT (branch experiment/new-target): does predicting something else than "hit target" work better?
# same walk forward as walk_forward_xgb, every target + model gets the exact same windows
# python -m scripts.experiment_targets --group all

SEED = 42
JOBS = 1
TARGETS = {  # name -> (kind, how to make y). picks = setups the model says to take
    "hit_target": ("clf", lambda d: (d["label"] == 1).astype(int)),      # current label, 22%
    "profitable": ("clf", lambda d: (d["ret_R"] > 0).astype(int)),       # any profit incl time exits, 47%
    "not_stopped": ("clf", lambda d: (d["barrier"] != "sl").astype(int)),  # avoid stop outs, 55%
    "ret_R": ("reg", lambda d: d["ret_R"].astype(float)),                # predict R directly
}


def make_model(kind, algo, params, y):
    if algo == "logit":  # simple check, if this does as well as xgb theres nothing nonlinear to find
        lin = LogisticRegression(C=params["C"], max_iter=2000) if kind == "clf" else Ridge(alpha=1 / params["C"])
        return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), lin)
    if kind == "clf":
        pos = max(int(y.sum()), 1)
        return XGBClassifier(objective="binary:logistic", scale_pos_weight=(len(y) - pos) / pos,
                             random_state=SEED, n_jobs=JOBS, **params)
    return XGBRegressor(objective="reg:pseudohubererror", random_state=SEED, n_jobs=JOBS, **params)  # huber so big gaps dont dominate


def score(model, X, kind):
    return model.predict_proba(X)[:, 1] if kind == "clf" else model.predict(X)


def inner_score(y, s, kind): # what tuning maximizes, ranking quality
    if kind == "clf":
        return roc_auc_score(y, s) if 0 < y.sum() < len(y) else np.nan
    return spearmanr(y, s).statistic


def grid_for(algo, mcfg):
    if algo == "logit":
        return [{"C": c} for c in (0.01, 0.1, 1.0)]
    g = mcfg["grid"]
    return [{**mcfg["xgb"], **dict(zip(g, combo))} for combo in itertools.product(*g.values())]


def walk_forward(df, X, y, kind, algo, mcfg):
    wf, emb = mcfg["walk_forward"], mcfg["split"]["embargo_days"]
    out = []
    for k, (tr, te) in enumerate(walk_forward_folds(df, wf["n_windows"], emb), 1):
        if len(tr) < wf["min_train"]:
            continue
        sub = df.iloc[tr].reset_index(drop=True)
        inner = walk_forward_folds(sub, wf["inner_folds"], emb)
        best, best_s = None, -np.inf
        for params in grid_for(algo, mcfg):  # tune inside this window's train only
            s = np.nanmean([inner_score(y[tr][v], score(make_model(kind, algo, params, y[tr][t]).fit(X[tr][t], y[tr][t]), X[tr][v], kind), kind)
                            for t, v in inner])
            if s > best_s:
                best, best_s = params, s
        m = make_model(kind, algo, best, y[tr]).fit(X[tr], y[tr])
        out.append(pd.DataFrame({"pos": te, "window": k, "score": score(m, X[te], kind)}))
    return pd.concat(out, ignore_index=True)


def gap_ci(r, pick, n=4000): # avg R picked - avg R skipped, bootstrap
    rng = np.random.default_rng(0)
    g = [r[i][pick[i]].mean() - r[i][~pick[i]].mean() for i in (rng.integers(0, len(r), len(r)) for _ in range(n))]
    return np.percentile(g, [2.5, 97.5])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", default="all")
    ap.add_argument("--targets", default=",".join(TARGETS))
    ap.add_argument("--models", default="xgb,logit")
    ap.add_argument("--jobs", type=int, default=1, help="xgb threads")
    args = ap.parse_args()
    global JOBS
    JOBS = args.jobs
    targets = {t: TARGETS[t] for t in args.targets.split(",")}

    mcfg = load_yaml("model.yaml")
    feats = mcfg["features"] + [f for f in REL_FEATS if f not in mcfg["features"]]
    df = load_dataset(args.group)
    X = df[feats].to_numpy(dtype=float)
    rows, preds = [], []
    for (tname, (kind, make_y)), algo in itertools.product(targets.items(), args.models.split(",")):
        y = make_y(df).to_numpy()
        p = walk_forward(df, X, y, kind, algo, mcfg)
        yt, s, r = y[p["pos"]], p["score"].to_numpy(), df["ret_R"].to_numpy()[p["pos"]]

        # picks: classifier = prob >= 0.5 for "good" class, regressor = predicted R > 0
        # also top 25% of scores within each window so every target is compared on the same # of trades
        pick = s >= (0.5 if kind == "clf" else 0.0)
        top = (p.groupby("window")["score"].rank(pct=True) > 0.75).to_numpy()
        row = {"target": tname, "model": algo, "n": len(p)}
        if kind == "clf":
            row.update({"base_rate": yt.mean(), "accuracy": accuracy_score(yt, pick.astype(int)),
                        "majority_acc": max(yt.mean(), 1 - yt.mean()), "roc_auc": roc_auc_score(yt, s)})
        else:
            row.update({"spearman": spearmanr(yt, s).statistic,
                        "sign_accuracy": float(np.mean((s > 0) == (yt > 0))), "majority_acc": max((yt > 0).mean(), (yt <= 0).mean())})
        lo, hi = gap_ci(r, top)
        row.update({"picks": int(pick.sum()), "avg_R_picks": r[pick].mean() if pick.any() else np.nan,
                    "avg_R_top25": r[top].mean(), "avg_R_rest": r[~top].mean(), "top25_gap_lo": lo, "top25_gap_hi": hi,
                    "avg_R_all": r.mean()})
        rows.append(row)
        preds.append(p.assign(target=tname, model=algo, setup_id=df["setup_id"].to_numpy()[p["pos"]]))
        print(f"{tname:12s} {algo:5s} " + ", ".join(f"{k} {v:.3f}" for k, v in row.items() if isinstance(v, float)))

    res = pd.DataFrame(rows)
    res.to_csv(PROCESSED_DIR / f"exp_targets_g{args.group}.csv", index=False)
    pd.concat(preds, ignore_index=True).to_parquet(PROCESSED_DIR / f"exp_targets_preds_g{args.group}.parquet", index=False)
    print("\n" + res.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
