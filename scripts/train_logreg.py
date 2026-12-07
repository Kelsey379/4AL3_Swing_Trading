import argparse
import json
import joblib

from classifiers.dataset import load_dataset
from classifiers.logreg import coef_share, evaluate, training, tune_model
from classifiers.splits import time_split, walk_forward_folds
from common.config import DATA_DIR, PROCESSED_DIR, load_yaml

# logistic regression baseline, same split / features / threshold as train_xgb so results compare directly

# python -m scripts.train_logreg --group all


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", default="all", help="1, 2, 3 or all")
    args = ap.parse_args()

    mcfg = load_yaml("model.yaml")
    if "logreg" not in mcfg or "logreg_grid" not in mcfg:
        raise SystemExit("add the logreg: and logreg_grid: blocks to config/model.yaml first")
    sc = mcfg["split"]
    feats = mcfg["features"]
    df = load_dataset(args.group)
    missing = [f for f in feats if f not in df.columns]
    # macro cols only there if build_macro_features ran for the same group
    if missing:
        raise SystemExit(f"missing features {missing}, run python -m scripts.build_macro_features --group {args.group}")
    print(f"{len(df)} labeled setups, {df['label'].mean():.1%} wins, "
          f"{df['signal_time'].min():%Y-%m-%d} to {df['signal_time'].max():%Y-%m-%d}")

    train_idx, test_idx = time_split(df, sc["test_frac"], sc["embargo_days"])
    train, test = df.iloc[train_idx].reset_index(drop=True), df.iloc[test_idx].reset_index(drop=True)
    print(f"train: {len(train)} ({train['signal_time'].min():%Y-%m-%d} to {train['signal_time'].max():%Y-%m-%d}), "
          f"test: {len(test)} ({test['signal_time'].min():%Y-%m-%d} to {test['signal_time'].max():%Y-%m-%d}), "
          f"{len(df) - len(train) - len(test)} purged")

    X_train, y_train = train[feats].to_numpy(dtype=float), train["label"].to_numpy()
    X_test, y_test = test[feats].to_numpy(dtype=float), test["label"].to_numpy()

    # tune C on train only w/ walk forward folds
    folds = walk_forward_folds(train, sc["n_folds"], sc["embargo_days"])
    best, tuning = tune_model(X_train, y_train, folds, mcfg["logreg"], mcfg["logreg_grid"])
    print("\nsettings (mean pr_auc over folds):")
    print(tuning.round(3).to_string(index=False))
    print("best:", best)

    # fit on all of train, check test ONCE
    model = training(X_train, y_train, best)
    prob = model.predict_proba(X_test)[:, 1]
    res = evaluate(y_test, prob, mcfg["threshold"])
    print("\ntest results:")
    for k, v in res.items():
        print(f"{k}: {v:.3f}" if isinstance(v, float) else f"{k}: {v}")

    picked = test[prob >= mcfg["threshold"]]
    if len(picked):
        print(f"\navg R of test setups the model picks: {picked['ret_R'].mean():.3f} ({len(picked)} trades) "
              f"vs all test setups: {test['ret_R'].mean():.3f}")

    # signed, + = higher value pushes toward a win
    coefs = coef_share(model, feats).sort_values(key=abs, ascending=False)
    print("\ncoefficients (share of total |coef|):")
    print(coefs.round(3).to_string())

    # save everything for the write up + compare_models
    models_dir = DATA_DIR / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, models_dir / f"logreg_g{args.group}.joblib")
    tuning.to_csv(PROCESSED_DIR / f"logreg_tuning_g{args.group}.csv", index=False)
    test.assign(prob=prob)[["setup_id", "ticker", "signal_time", "label", "ret_R", "prob"]].to_parquet(
        PROCESSED_DIR / f"logreg_test_preds_g{args.group}.parquet", index=False)
    with open(PROCESSED_DIR / f"logreg_results_g{args.group}.json", "w", encoding="utf-8") as f:
        json.dump({"best_params": best, "test": res, "coefficients": coefs.round(4).to_dict(),
                   "n_train": len(train), "n_test": len(test)}, f, indent=2, default=float)
    print(f"\nsaved model + results to {models_dir} and {PROCESSED_DIR}")


if __name__ == "__main__":
    main()
