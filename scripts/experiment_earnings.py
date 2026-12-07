import argparse
import time
import numpy as np
import pandas as pd
import yfinance as yf
from sklearn.metrics import roc_auc_score

from classifiers.dataset import load_dataset
from common.config import DATA_DIR, PROCESSED_DIR, load_yaml, tickers_for
from scripts import experiment_targets as et

# EXPERIMENT (branch experiment/earnings): do earnings reports during the hold explain bad trades?
# plan set before looking: dev = our 76 tickers, confirm ONCE on the other s&p 500 tickers
# only uses WHEN earnings are (scheduled dates), never the results. dates are usually known weeks ahead
# python -m scripts.experiment_earnings --pull     <- earnings dates from yahoo, data/raw/earnings/
# python -m scripts.experiment_earnings --build    <- features for setups_gall + setups_gsp500
# python -m scripts.experiment_earnings --eval     <- skip rule + walk forward xgb w/ and w/o

EARN_DIR = DATA_DIR / "raw" / "earnings"
EARN_FEATS = ["earn_in_hold", "bdays_to_earn", "bdays_since_earn"]
HOLD_BDAYS = 5  # 10 bars = 5 trading days
CAP = 70


def pull(tickers, pause=0.3):
    EARN_DIR.mkdir(parents=True, exist_ok=True)
    rows, bad = [], []
    for i, t in enumerate(tickers, 1):
        try:
            e = yf.Ticker(t).get_earnings_dates(limit=25)
        except Exception:
            e = None
        if e is None or e.empty:
            bad.append(t)
        else:
            rows.append(pd.DataFrame({"ticker": t, "earn_time": e.index.tz_convert("America/New_York")}))
        if i % 50 == 0:
            print(f"{i}/{len(tickers)}")
        time.sleep(pause)
    out = pd.concat(rows, ignore_index=True).drop_duplicates()
    out.to_parquet(EARN_DIR / "earnings_dates.parquet", index=False)
    print(f"{len(out)} dates for {out['ticker'].nunique()} tickers, none for {len(bad)}: {', '.join(bad)}")


def gap_day(t): # the open where the report hits the price. before 9:30 = that day, else next trading day
    day = t.tz_localize(None).normalize()
    before_open = (t.hour + t.minute / 60) < 9.5
    return np.where(before_open, day + pd.offsets.BDay(0), day + pd.offsets.BDay(1))  # BDay(0) rolls a weekend report to monday


def earnings_features(setups, dates):
    d = dates.assign(gap=pd.to_datetime(gap_day(pd.DatetimeIndex(dates["earn_time"]))))
    out = []
    for tk, s in setups.groupby("ticker", sort=False):
        g = np.sort(d.loc[d["ticker"] == tk, "gap"].unique()).astype("datetime64[D]")
        sig = pd.DatetimeIndex(s["signal_bar_end"]).tz_localize(None).normalize().to_numpy().astype("datetime64[D]")
        # a gap on the signal day happened at 9:30, before either signal bar closed, so its already known (past)
        # 10 bars from entry reach the open 5 trading days later for both morning + afternoon signals
        nxt = np.full(len(s), np.datetime64("NaT"), dtype="datetime64[D]")
        prv = nxt.copy()
        if len(g):
            j = np.searchsorted(g, sig, side="right")  # first gap strictly after signal day
            nxt = np.where(j < len(g), g[np.minimum(j, len(g) - 1)], np.datetime64("NaT"))
            k = np.searchsorted(g, sig, side="right") - 1  # last gap on/before signal day
            prv = np.where(k >= 0, g[np.maximum(k, 0)], np.datetime64("NaT"))
        to = np.where(np.isnat(nxt), np.nan, np.busday_count(sig, np.where(np.isnat(nxt), sig, nxt)))
        since = np.where(np.isnat(prv), np.nan, np.busday_count(np.where(np.isnat(prv), sig, prv), sig))
        out.append(pd.DataFrame({"setup_id": s["setup_id"].to_numpy(),
                                 "earn_in_hold": (to <= HOLD_BDAYS).astype(float) if len(g) else np.nan,
                                 "bdays_to_earn": np.minimum(to, CAP), "bdays_since_earn": np.minimum(since, CAP)}))
    return pd.concat(out, ignore_index=True)


def rule_table(d, name): # skip any setup w/ earnings inside the hold
    rows = []
    for lab, x in [("earnings in hold", d[d["earn_in_hold"] == 1]), ("no earnings", d[d["earn_in_hold"] == 0])]:
        r = x["ret_R"]
        rows.append({"universe": name, "setups": lab, "n": len(x), "avg_R": r.mean(), "hit_target": x["label"].mean(),
                     "stopped": (x["barrier"] == "sl").mean(), "worse_than_-1.5R": (r < -1.5).mean(), "worst_R": r.min()})
    rng = np.random.default_rng(0)
    a, b = d.loc[d["earn_in_hold"] == 1, "ret_R"].to_numpy(), d.loc[d["earn_in_hold"] == 0, "ret_R"].to_numpy()
    gap = [rng.choice(a, len(a)).mean() - rng.choice(b, len(b)).mean() for _ in range(4000)]
    print(f"{name}: avg R earnings-in-hold minus no-earnings = {a.mean() - b.mean():+.3f}, CI {np.percentile(gap, 2.5):+.3f} to {np.percentile(gap, 97.5):+.3f}")
    print(f"  take every setup avg R {d['ret_R'].mean():.3f} ({len(d)}) vs skip earnings {b.mean():.3f} ({len(b)})")
    return rows


def load_universe(name):
    if name == "dev":
        d = load_dataset("all")
        e = pd.read_parquet(PROCESSED_DIR / "earn_gall.parquet")
    else:
        d = load_dataset("sp500")
        d = d[~d["ticker"].isin(tickers_for("all"))].reset_index(drop=True)  # holdout = tickers we never developed on
        e = pd.read_parquet(PROCESSED_DIR / "earn_gsp500.parquet")
    return d.merge(e, on="setup_id", how="left").sort_values("signal_time").reset_index(drop=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pull", action="store_true")
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--eval", action="store_true")
    ap.add_argument("--jobs", type=int, default=16)
    args = ap.parse_args()

    if args.pull:
        pull(load_yaml("sp500.yaml")["tickers"])

    if args.build:
        dates = pd.read_parquet(EARN_DIR / "earnings_dates.parquet")
        for g in ("all", "sp500"):
            s = pd.read_parquet(PROCESSED_DIR / f"setups_g{g}.parquet")
            f = earnings_features(s, dates)
            f.to_parquet(PROCESSED_DIR / f"earn_g{g}.parquet", index=False)
            print(f"{g}: {len(f)} setups, {f['earn_in_hold'].mean():.1%} have earnings in hold, "
                  f"{f['bdays_to_earn'].isna().mean():.1%} no date found")

    if args.eval:
        et.JOBS = args.jobs
        mcfg = load_yaml("model.yaml")
        base = mcfg["features"] + ["rs_spy_20", "rs_spy_short", "rs_rank_20"]
        rules, res = [], []
        for uni in ("dev", "holdout"):
            d = load_universe(uni)
            rules += rule_table(d, uni)
            for tname in ("hit_target", "profitable"):
                kind, make_y = et.TARGETS[tname]
                y = make_y(d).to_numpy()
                for fname, feats in [("24 feats", base), ("24 + earnings", base + EARN_FEATS)]:
                    p = et.walk_forward(d, d[feats].to_numpy(dtype=float), y, kind, "xgb", mcfg)
                    yt, s, r = y[p["pos"]], p["score"].to_numpy(), d["ret_R"].to_numpy()[p["pos"]]
                    top = (p.groupby("window")["score"].rank(pct=True) > 0.75).to_numpy()
                    rng = np.random.default_rng(0)
                    boot = [roc_auc_score(yt[i], s[i]) for i in (rng.integers(0, len(yt), len(yt)) for _ in range(1000))]
                    lo, hi = et.gap_ci(r, top)
                    row = {"universe": uni, "target": tname, "features": fname, "n": len(p), "roc_auc": roc_auc_score(yt, s),
                           "roc_lo": np.percentile(boot, 2.5), "roc_hi": np.percentile(boot, 97.5),
                           "avg_R_top25": r[top].mean(), "avg_R_rest": r[~top].mean(), "gap_lo": lo, "gap_hi": hi}
                    res.append(row)
                    print("  " + ", ".join(f"{k} {v:.3f}" if isinstance(v, float) else f"{k} {v}" for k, v in row.items()))
        pd.DataFrame(rules).to_csv(PROCESSED_DIR / "exp_earnings_rule.csv", index=False)
        pd.DataFrame(res).to_csv(PROCESSED_DIR / "exp_earnings_model.csv", index=False)
        print("\n" + pd.DataFrame(rules).round(3).to_string(index=False))
        print("\n" + pd.DataFrame(res).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
