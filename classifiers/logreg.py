import itertools
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from classifiers.xgb import SEED, evaluate

# simple trained baseline for xgb/lgbm, same folds + scoring so results compare


def training(X_train, y_train, params):
    # NaNs -> train median, scaled so C hits each feature the same, balanced = same upweighting as xgb/lgbm
    model = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                          LogisticRegression(class_weight="balanced", max_iter=2000, random_state=SEED, **params))
    model.fit(X_train, y_train)
    return model


def cross_validation(X, y, folds, params):
    scores = []
    for train_idx, val_idx in folds:
        model = training(X[train_idx], y[train_idx], params)
        prob = model.predict_proba(X[val_idx])[:, 1]
        scores.append(evaluate(y[val_idx], prob)["pr_auc"])
    return scores


def tune_model(X, y, folds, base_params, grid):
    # same as xgb.tune_model, score = mean pr_auc over folds
    records = []
    keys = list(grid)
    for combo in itertools.product(*grid.values()):
        params = {**base_params, **dict(zip(keys, combo))}
        scores = cross_validation(X, y, folds, params)
        records.append({**dict(zip(keys, combo)), "mean_pr_auc": np.nanmean(scores), "std_pr_auc": np.nanstd(scores),
                        **{f"fold_{k + 1}": s for k, s in enumerate(scores)}})

    results = pd.DataFrame(records).sort_values("mean_pr_auc", ascending=False).reset_index(drop=True)
    best = {**base_params, **{k: results.loc[0, k] for k in keys}}
    best = {k: (v.item() if isinstance(v, np.generic) else v) for k, v in best.items()}
    return best, results


def coef_share(model, feats):
    # features are scaled so coef size compares, share of total |coef| (sums to 1) like gain_share in lgbm
    coef = pd.Series(model[-1].coef_[0], index=feats)
    total = coef.abs().sum()
    return coef / total if total > 0 else coef
