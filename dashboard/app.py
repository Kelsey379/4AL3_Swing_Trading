import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # streamlit runs from dashboard/ so repo root isnt on path

import pandas as pd
import streamlit as st

from common.config import PROCESSED_DIR, load_strategy, load_yaml
from dashboard.probs import (at_threshold, bdays_old, feature_breakdown, filter_setups, in_group, last_bar, load_model,
                             missing_files, pending_setups, score_setups, test_details, test_predictions)
from data_collection.ohlcv import TZ

# run train_xgb first
# streamlit run dashboard/app.py

MODEL_GROUP = "all"  # only trained one model so far, on every ticker
STALE_BDAYS = 2 # older than this = open setups prob closed
EXIT_NAMES = {"tp": "Target", "sl": "Stop", "time": "Time limit"}


@st.cache_data
def load_all():
    mcfg = load_yaml("model.yaml")
    model = load_model(MODEL_GROUP)
    pending = score_setups(pending_setups(MODEL_GROUP), model, mcfg["features"])
    with open(PROCESSED_DIR / f"xgb_results_g{MODEL_GROUP}.json", encoding="utf-8") as f:
        results = json.load(f)
    test = test_details(test_predictions(MODEL_GROUP), mcfg["features"], MODEL_GROUP)
    return mcfg, pending, test, results, last_bar(MODEL_GROUP)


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

# per setup breakdown, filter the test setups then look at one
st.header("Per-setup breakdown", anchor=False)
st.write("Filter the test setups to see which ones the model scored well or badly, then pick one setup to see "
         "its trade and how its features compare to the other test setups.")
c1, c2, c3, c4 = st.columns(4)
tickers = c1.multiselect("Ticker", sorted(t["ticker"].unique()))
outcomes = c2.multiselect("Outcome", ["Win", "Loss"])
exits = c3.multiselect("Exit type", list(EXIT_NAMES), format_func=EXIT_NAMES.get)
pick = c4.selectbox("Picked by the model", ["Any", "Yes", "No"])
f = filter_setups(t, threshold, tickers, outcomes, exits, {"Any": None, "Yes": True, "No": False}[pick])
f = f.sort_values("prob", ascending=False)

st.markdown(f"#### {len(f)} of {len(t)} test setups")
if f.empty:
    st.write("No test setups match these filters.")
    st.stop()
st.dataframe(pd.DataFrame({
    "Ticker": f["ticker"],
    "Signal (ET)": show_time(f["signal_time"]),
    "Score": f["prob"],
    "Picked": (f["prob"] >= threshold).map({True: "Yes", False: "No"}),
    "Outcome": f["label"].map({1: "Win", 0: "Loss"}),
    "Exit": f["barrier"].map(EXIT_NAMES),
    "Bars held": f["bars_held"],
    "R": f["ret_R"].round(2),
}), hide_index=True, width="stretch",
    column_config={"Score": SCORE_COL, "R": st.column_config.NumberColumn("R", format="%+.2f")})
st.caption(f"Win rate {pct(f['label'].mean())}, {pct((f['ret_R'] > 0).mean())} made money, "
           f"average {r(f['ret_R'].mean())} per trade.")

# one setup, highest score first
names = {s.setup_id: f"{s.ticker}, {s.signal_time:%b %d %H:%M}, score {s.prob:.2f}" for s in f.itertuples()}
sid = st.selectbox("Setup", list(names), format_func=names.get)
row = f.set_index("setup_id").loc[sid]
left, right = st.columns(2)
with left:
    st.subheader("Trade", anchor=False)
    st.table(pd.DataFrame({"": [
        f"{row['entry_time']:%Y-%m-%d %H:%M}", f"{row['entry_price']:.2f}", f"{row['stop']:.2f}",
        f"{row['target']:.2f}", f"{row['exit_time']:%Y-%m-%d %H:%M}", f"{row['exit_price']:.2f}",
        EXIT_NAMES.get(row["barrier"], row["barrier"]), f"{row['bars_held']:.0f}", r(row["ret_R"]),
        "Win" if row["label"] == 1 else "Loss",
    ]}, index=["Entry (ET)", "Entry price", "Stop", "Target", "Exit (ET)", "Exit price", "Exit type", "Bars held",
               "R", "Outcome"]))
    # time exits can make money but still count as losses
    if row["barrier"] == "time" and row["ret_R"] > 0:
        st.caption("This trade made money but is counted as a loss because it hit the time limit before the target.")
with right:
    st.subheader("Features", anchor=False)
    fb = feature_breakdown(row, t, [c for c in mcfg["features"] if c in t.columns])
    st.dataframe(fb, hide_index=True, width="stretch", column_config={
        "feature": "Feature", "value": st.column_config.NumberColumn("Value", format="%.3f"),
        "test_median": st.column_config.NumberColumn("Test median", format="%.3f"),
        "percentile": st.column_config.ProgressColumn("Percentile", min_value=0.0, max_value=1.0, format="percent",
                                                      help="Share of test setups in this group with a lower value.")})
