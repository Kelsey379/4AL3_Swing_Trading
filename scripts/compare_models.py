import argparse

import pandas as pd

from backtest.compare import comparison_table, error_examples, errors_by_exit, split_table
from classifiers.dataset import load_dataset
from common.config import PROCESSED_DIR, load_yaml

# xgb vs lgbm vs logreg vs baselines on the test set, plus split sizes and error tables. run the train scripts first

# python -m scripts.compare_models --group all


def show(title, df):
    print(f"\n{title}")
    print(df.round(3).to_string())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", default="all", help="1, 2, 3 or all")
    ap.add_argument("--top", type=float, default=0.2, help="fraction of top scored setups for avg R")
    ap.add_argument("--examples", type=int, default=5, help="error examples of each kind")
    args = ap.parse_args()
    g = args.group

    mcfg = load_yaml("model.yaml")
    thr = mcfg["threshold"]
    models = {}
    for name, f in [("XGBoost", "xgb"), ("LightGBM", "lgbm"), ("Logistic regression", "logreg")]:
        p = PROCESSED_DIR / f"{f}_test_preds_g{g}.parquet"
        if p.exists():
            models[name] = pd.read_parquet(p)
        else:
            print(f"no {p.name}, skipping {name} (python -m scripts.train_{f} --group {g})")
    if not models:
        raise SystemExit("no test preds found, run train_xgb or train_lgbm first")

    ids = [set(t["setup_id"]) for t in models.values()]
    # rows only line up if both models were tested on the same setups
    if any(i != ids[0] for i in ids):
        raise SystemExit("model test sets differ, rerun the train scripts on the same data")

    df = load_dataset(g)
    sc = mcfg["split"]
    splits = split_table(df, ids[0], sc["n_folds"], sc["embargo_days"])
    show("split sizes (win_rate = label 1, *_share = how trades exit)", splits)

    table = comparison_table(models, thr, args.top)
    show(f"test set comparison (threshold {thr})", table)

    # barrier isnt in the preds files
    exits = df[["setup_id", "barrier"]]
    detail = {name: t.merge(exits, on="setup_id", how="left") for name, t in models.items()}
    by_exit = pd.concat({name: errors_by_exit(t, thr) for name, t in detail.items()})
    show("test setups by exit type (label_win = counted as a win, profitable = R > 0)", by_exit)

    ex = pd.concat({name: error_examples(t, args.examples) for name, t in detail.items()})
    show("most confident mistakes", ex.drop(columns="setup_id"))

    splits.to_csv(PROCESSED_DIR / f"split_sizes_g{g}.csv")
    table.to_csv(PROCESSED_DIR / f"model_comparison_g{g}.csv")
    by_exit.to_csv(PROCESSED_DIR / f"errors_by_exit_g{g}.csv")
    ex.to_csv(PROCESSED_DIR / f"error_examples_g{g}.csv")
    print(f"\nsaved split_sizes, model_comparison, errors_by_exit, error_examples (g{g}) to {PROCESSED_DIR}")


if __name__ == "__main__":
    main()
