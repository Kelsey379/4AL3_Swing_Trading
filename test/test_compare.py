import numpy as np
import pandas as pd
from backtest.compare import comparison_table, error_examples, errors_by_exit, split_table, top_avg_r

TZ = "America/New_York"


def preds(probs, labels, rets, barriers=None):
    n = len(probs)
    return pd.DataFrame({"setup_id": range(n), "ticker": ["A"] * n,
                         "signal_time": pd.date_range("2026-09-01", periods=n, tz=TZ),
                         "prob": probs, "label": labels, "ret_R": rets,
                         "barrier": barriers or ["sl"] * n})


def test_majority_vote_and_every_setup():
    t = preds([0.2, 0.6, 0.7, 0.4], [0, 1, 0, 0], [-1.0, 2.0, -1.0, 0.5])
    c = comparison_table({"m": t}, 0.5)
    # majority = all losses, 3 of 4 right
    assert np.isclose(c.loc["majority vote", "accuracy"], 0.75)
    assert c.loc["majority vote", "predicted_wins"] == 0
    # every setup takes all 4 trades
    assert np.isclose(c.loc["every setup", "avg_r_picked"], 0.125)
    assert np.isclose(c.loc["every setup", "precision"], 0.25)
    assert np.isclose(c.loc["m", "avg_r_picked"], 0.5)


def test_top_avg_r():
    t = preds([0.1, 0.9, 0.8, 0.2, 0.3], [0, 1, 0, 0, 0], [-1.0, 2.0, 1.0, -1.0, -1.0])
    # top 40% of 5 = the 2 highest scores
    assert np.isclose(top_avg_r(t, 0.4), 1.5)
    # constant scores cant be ranked
    assert np.isnan(top_avg_r(t.assign(prob=0.5), 0.4))


def test_errors_by_exit_time_exits_profitable_but_losses():
    t = preds([0.6, 0.4, 0.7], [0, 0, 1], [0.5, -1.0, 2.0], ["time", "sl", "tp"])
    e = errors_by_exit(t, 0.5)
    assert e.loc["time limit", "label_win"] == 0 and e.loc["time limit", "profitable"] == 1
    assert e.loc["target", "picked"] == 1 and e.loc["stop", "picked"] == 0


def test_error_examples_picks_confident_mistakes():
    t = preds([0.9, 0.3, 0.1, 0.8], [0, 0, 1, 1], [-1.0, -1.0, 2.0, 2.0])
    ex = error_examples(t, 1)
    assert ex.loc[ex["kind"] == "high score loss", "prob"].item() == 0.9
    assert ex.loc[ex["kind"] == "low score win", "prob"].item() == 0.1


def test_split_table_purges_before_test():
    n = 40
    st = pd.date_range("2026-01-01", periods=n, freq="D", tz=TZ)
    df = pd.DataFrame({"setup_id": range(n), "signal_time": st, "exit_time": st + pd.Timedelta(days=5),
                       "label": [0, 1] * (n // 2), "barrier": ["sl", "tp"] * (n // 2)})
    s = split_table(df, range(32, n), n_folds=2, embargo_days=3)
    assert s.loc["test", "setups"] == 8
    # trades still open within 3 days of the test start are dropped from train
    assert s.loc["train", "setups"] + s.loc["purged (embargo)", "setups"] == 32
    assert s.loc["purged (embargo)", "setups"] == 8
