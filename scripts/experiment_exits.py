import numpy as np
import pandas as pd

from backtest.metrics import summarize
from common.config import PROCESSED_DIR, load_strategy, tickers_for
from data_collection.ohlcv import TZ, drop_incomplete, load_cached_hourly, resample_4h

# EXPERIMENT (branch experiment/exits): change how trades are managed, not what the model predicts
# plan set before looking: 4 variants vs baseline. a variant only counts if it beats baseline on
# total R AND sharpe on our 76 tickers, then it gets checked ONCE on the other s&p 500 tickers
# same setups for every variant (one position per ticker from the baseline labels)
# python -m scripts.experiment_exits

VARIANTS = {
    "baseline": {},                         # 1.5 atr stop, 3 atr target, 10 bars (same as labeler)
    "time_6": {"horizon": 6},               # shorter time limit
    "breakeven": {"be_at": 1.0},            # stop to entry once up 1R
    "partial": {"part_at": 1.5},            # half off at +1.5R, rest runs
}


def simulate(o, h, l, c, ends, e, entry, risk, tgt_mult, horizon=10, be_at=None, part_at=None):
    stop, target = entry - risk, entry + tgt_mult * risk
    left, booked, partial_done = 1.0, 0.0, False
    last = e + horizon - 1
    if last >= len(o):
        return np.nan, pd.NaT  # still open
    for j in range(e, last + 1):
        if o[j] <= stop:  # gap thru stop, fill at open
            return booked + left * (o[j] - entry) / risk, ends[j]
        if o[j] >= target:
            return booked + left * (o[j] - entry) / risk, ends[j]
        if l[j] <= stop:  # conservative: stop first if both in one bar
            return booked + left * (stop - entry) / risk, ends[j]
        if part_at and not partial_done and h[j] >= entry + part_at * risk:
            booked, left, partial_done = 0.5 * part_at, 0.5, True
        if h[j] >= target:
            return booked + left * (target - entry) / risk, ends[j]
        if be_at and h[j] >= entry + be_at * risk:  # after the bar, never inside it
            stop = max(stop, entry)
    return booked + left * (c[last] - entry) / risk, ends[last]


def load_bars(t, now):
    return drop_incomplete(resample_4h(load_cached_hourly(t)), now)


def run(setups, cfg, now):
    lc = cfg["labels"]
    tgt_mult = lc["target_atr"] / lc["stop_atr"]
    out = {v: [] for v in VARIANTS}
    for tk, s in setups.groupby("ticker"):
        b = load_bars(tk, now)
        o, h, l, c = (b[k].to_numpy(float) for k in ("Open", "High", "Low", "Close"))
        ends = b["bar_end"].to_numpy()
        for _, r in s.iterrows():
            e = b.index.get_loc(r["entry_time"])
            for v, kw in VARIANTS.items():
                ret, ex = simulate(o, h, l, c, ends, e, r["entry_price"], r["entry_price"] - r["stop"], tgt_mult, **kw)
                out[v].append({"setup_id": r["setup_id"], "ret_R": ret, "exit_time": ex})
    return {v: pd.DataFrame(rows) for v, rows in out.items()}


def spy_filter(setups, now, n=100): # spy 4h close above its 100 bar avg (~50 days) at the signal bar
    b = load_bars("SPY", now)
    up = (b["Close"] > b["Close"].rolling(n, min_periods=n).mean())
    return setups["signal_time"].map(up).fillna(False).to_numpy(bool)


def paired_ci(a, b, n=4000): # avg of (variant - baseline) per setup
    rng = np.random.default_rng(0)
    d = a - b
    d = d[np.isfinite(d)]  # setups the sim couldnt finish (data ran out) dropped
    return np.percentile([d[rng.integers(0, len(d), len(d))].mean() for _ in range(n)], [2.5, 97.5])


def report(name, res, setups, up):
    base = res["baseline"].set_index("setup_id")["ret_R"]
    rows = []
    for v, df in list(res.items()) + [("spy_filter", res["baseline"][up])]:
        t = df.dropna(subset=["ret_R"]).assign(exit_time=lambda x: pd.to_datetime(x["exit_time"], utc=True).dt.tz_convert(TZ))
        s = summarize(t)
        row = {"universe": name, "variant": v, **s, "ret_per_dd": s["total_R"] / s["max_drawdown_R"]}
        if v in VARIANTS and v != "baseline":
            lo, hi = paired_ci(t.set_index("setup_id")["ret_R"].reindex(base.index).to_numpy(), base.to_numpy())
            row.update(diff_lo=lo, diff_hi=hi)
        if v == "spy_filter":
            a, b2 = res["baseline"]["ret_R"][up].dropna().to_numpy(), res["baseline"]["ret_R"][~up].dropna().to_numpy()
            rng = np.random.default_rng(0)
            g = [rng.choice(a, len(a)).mean() - rng.choice(b2, len(b2)).mean() for _ in range(4000)]
            row.update(diff_lo=np.percentile(g, 2.5), diff_hi=np.percentile(g, 97.5))  # in filter minus out of filter
        rows.append(row)
    return rows


def main():
    cfg = load_strategy()
    now = pd.Timestamp.now(tz=TZ)
    rows = []
    for name, path in [("dev", "setups_gall.parquet"), ("holdout", "setups_gsp500.parquet")]:
        s = pd.read_parquet(PROCESSED_DIR / path)
        s = s[s["label"].notna()]
        s = s[~s["ticker"].isin(tickers_for("all"))] if name == "holdout" else s
        s = s.reset_index(drop=True)
        res = run(s, cfg, now)
        check = res["baseline"].set_index("setup_id")["ret_R"].reindex(s["setup_id"]).to_numpy() - s["ret_R"].to_numpy()
        print(f"{name}: {len(s)} setups, sim baseline vs labeler max diff {np.nanmax(np.abs(check)):.4f}, "
              f"{np.isnan(check).sum()} not matched")
        up = spy_filter(s, now)
        print(f"  spy filter on for {up.mean():.1%} of setups")
        rows += report(name, res, s, up)
    out = pd.DataFrame(rows)
    out.to_csv(PROCESSED_DIR / "exp_exits.csv", index=False)
    pd.set_option("display.width", 200)
    print("\n" + out.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
