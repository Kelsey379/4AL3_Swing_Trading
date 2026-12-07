import numpy as np
from classifiers.logreg import coef_share, training, tune_model
from classifiers.xgb import evaluate


def easy_data(seed=0, n=400):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 2))
    # x0 high = win, ~20% wins
    y = (X[:, 0] > 0.8).astype(int)
    return X, y


def test_model_learns_an_easy_signal():
    X, y = easy_data()
    model = training(X[:300], y[:300], {"C": 1.0})
    r = evaluate(y[300:], model.predict_proba(X[300:])[:, 1])
    assert r["roc_auc"] > 0.95


def test_training_handles_nans():
    X, y = easy_data()
    X[::7, 1] = np.nan
    model = training(X[:300], y[:300], {"C": 1.0})
    assert not np.isnan(model.predict_proba(X[300:])).any()


def test_tune_model_picks_from_grid():
    X, y = easy_data(1, 300)
    folds = [(np.arange(0, 100), np.arange(100, 200)), (np.arange(0, 200), np.arange(200, 300))]
    best, results = tune_model(X, y, folds, {}, {"C": [0.001, 1.0]})
    assert best["C"] in (0.001, 1.0) and len(results) == 2


def test_coef_share_signal_feature_biggest():
    X, y = easy_data()
    s = coef_share(training(X, y, {"C": 1.0}), ["signal", "noise"])
    assert np.isclose(s.abs().sum(), 1) and s["signal"] > abs(s["noise"])
