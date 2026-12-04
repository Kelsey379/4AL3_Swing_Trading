import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # streamlit runs from dashboard/ so repo root isnt on path

import pandas as pd
import streamlit as st

from common.config import PROCESSED_DIR, load_strategy, load_yaml
from dashboard.probs import (at_threshold, bdays_old, in_group, last_bar, load_model, missing_files, pending_setups,
                             score_setups, test_predictions)
from data_collection.ohlcv import TZ

# run train_xgb first
# streamlit run dashboard/app.py

MODEL_GROUP = "all"  # only trained one model so far, on every ticker
STALE_BDAYS = 2 # older than this = open setups prob closed


@st.cache_data
def load_all():
    mcfg = load_yaml("model.yaml")
    model = load_model(MODEL_GROUP)
    pending = score_setups(pending_setups(MODEL_GROUP), model, mcfg["features"])
    with open(PROCESSED_DIR / f"xgb_results_g{MODEL_GROUP}.json", encoding="utf-8") as f:
        results = json.load(f)
    return mcfg, pending, test_predictions(MODEL_GROUP), results, last_bar(MODEL_GROUP)


def pct(x, none="None picked"):
    return none if pd.isna(x) else f"{x:.1%}"


def r(x, none = "None picked"):
    return none if pd.isna(x) else f"{x:+.2f} R"


def show_time(s): # tz aware -> plain eastern time string
    return pd.to_datetime(s).dt.strftime("%Y-%m-%d %H:%M")


SCORE_COL = st.column_config.NumberColumn("Score", format="%.2f", help="Scores are not probabilities of a win, see the note at the top of the page.")

st.set_page_config(page_title="Setup scores", layout="wide")

# no model/setups = show the cmd to run, not a stack trace
missing = missing_files(MODEL_GROUP)
if missing:
    st.title("Setup scores", anchor=False)
    by_cmd = {}
    for name, cmd in missing: # train_xgb makes 3, list once
        by_cmd.setdefault(cmd, []).append(name)
    st.error("Some files the dashboard needs are missing. Run the following from the repo root and then reload the page:\n\n"
             + "\n".join(f"- `{cmd}` (creates {', '.join(names)})" for cmd, names in by_cmd.items()))
    st.stop()

try:
    mcfg, pending, test, results, newest = load_all()
except ValueError as e: # model + setups cols dont match
    st.title("Setup scores", anchor=False)
    st.error(f"The model and the setups file do not match: {e}. Rerun build_dataset and train_xgb so that both use the same features.")
    st.stop()


lab = load_strategy()["labels"]
now = pd.Timestamp.now(tz=TZ)
age = bdays_old(newest,now)
stale = age > STALE_BDAYS

with st.sidebar:
    group = st.selectbox("Ticker group", ["all", "1", "2", "3"],
                         format_func=lambda g: {"all": "All 76 tickers", "1": "Group 1: Technology",
                                                "2": "Group 2: Media, real estate and industrials",
                                                "3": "Group 3: Finance, energy and healthcare"}[g])
    threshold = st.slider("Minimum score to take a setup", 0.0, 1.0, float(mcfg["threshold"]), 0.01)
    st.caption(f"The threshold changes which setups are picked in both the open setups and the test results. "
               f"The model default is {mcfg['threshold']:.2f}.")
    st.caption(f"Price data up to {newest:%B %d, %H:%M} ET")

st.title("Setup scores", anchor=False)
st.write(f"Each moving average pullback setup is given a score by XGBoost, where a higher score means the model ranks it as "
         f"more likely to win. A setup is considered a win if the {lab['target_atr']:g}×ATR target is hit before the "
         f"{lab['stop_atr']:g}×ATR stop, within {lab['horizon_bars']} bars ({lab['horizon_bars'] // 2} trading days). Stop losses and time exits are counted as losses.")
st.write("The scores are not probabilities. Wins were weighted up during training to offset the class imbalance, so the "
         "scores run high. The win rates in the test results below are a better measure of how the setups actually did.")

if stale:
    st.warning(f"The price data ends on {newest:%B %d} at {newest:%H:%M} ET, which was {age} trading days ago. The open "
               f"setups below are from that date, so most of them have likely hit their stop, target or time limit "
               f"since then. To update the data, run `python -m scripts.pull_ohlcv --group all` and then "
               f"`python -m scripts.build_setups --group all`.")

# open setups first bc thats what you act on
p = in_group(pending, group)
take = p[p["prob"]>=threshold]
st.header("Open setups", anchor=False)
if p.empty:
    st.write(f"There are no open setups for this group as of {newest:%B %d}. New setups are detected when a "
             f"pullback bar closes, so check again after the next 4-hour bar.")
else:
    st.markdown(f"#### {len(take)} of {len(p)} open setups have a score of at least {threshold:.2f}"
                + (f" (as of {newest:%B %d})" if stale else ""))
    p = p.assign(take=p["prob"] >= threshold).sort_values(["take", "prob"], ascending=False) #takes on top
    st.dataframe(pd.DataFrame({
        "Ticker": p["ticker"],
        "Signal (ET)": show_time(p["signal_time"]),
        "Status" : p["stop"].isna().map({True: "Waiting for entry", False: "In trade"}),  # stop set at entry bar
        "Close": p["close"].round(2),
        "Stop": p["stop"].round(2),
        "Target": p["target"].round(2),
        "Score": p["prob"],
        "Take": p["take"].map({True: "Yes", False: "No"}),
    }), hide_index=True, width="stretch", column_config={"Score": SCORE_COL})
    st.caption("Open setups do not have an outcome yet. Waiting for entry means the next bar has not opened, so the "
               "stop and target are not set yet. In trade means the trade has not hit its stop, target or time limit.")

# test period
t = in_group(test, group)
st.header("Test period results", anchor=False)
if t.empty:
    st.write("This group has no setups in the test period, so there are no results to compare the scores against.")
    st.stop()

s = at_threshold(t, threshold)
st.write(f"The test period runs from {pd.to_datetime(t['signal_time']).min():%B %d, %Y} to "
         f"{pd.to_datetime(t['signal_time']).max():%B %d, %Y}. These setups were not used for training or tuning.")
st.table(pd.DataFrame({
    "Setups": [s["setups"], s["picked"]],
    "Win rate": [pct(s["win_rate_all"]), pct(s["win_rate_picked"])],
    "Avg R per trade": [r(s["avg_r_all"]), r(s["avg_r_picked"])],
}, index=["Every setup", f"Score at least {threshold:.2f}"]))
if s["picked"] and s["picked"]<30:
    st.caption(f"Only {s['picked']} setups are picked at this threshold, which is too few for the win rate to be reliable.")
st.write(f"The test ROC-AUC was {results['test']['roc_auc']:.2f}, which is close to the 0.5 for random guessing, "
         f"so the scores should only be used as a rough guide."
         + ("" if "vix_close" in mcfg["features"] else " The macro features are not in the model yet."))

with st.expander(f"All test setups ({len(t)})"):
    t = t.sort_values("prob", ascending=False)
    st.dataframe(pd.DataFrame({
        "Ticker": t["ticker"],
        "Signal (ET)": show_time(t["signal_time"]),
        "Score": t["prob"],
        "Picked": (t["prob"] >= threshold).map({True: "Yes", False: "No"}),
        "Outcome": t["label"].map({1: "Win", 0: "Loss"}),
        "R": t["ret_R"].round(2),
    }), hide_index=True, width="stretch",
            column_config={"Score": SCORE_COL, "R": st.column_config.NumberColumn("R", format="%+.2f")})
