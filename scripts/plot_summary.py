import argparse
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from backtest.baselines import detector_daily_returns
from common.config import DATA_DIR, PROCESSED_DIR, load_yaml
from data_collection.ohlcv import TZ
from scripts.run_baselines import closes_for



GROUPS = ["1", "2", "3"]

# summary charts 
# needs build_setups for group 1, 2, 3 and all, train_xgb (train_lgbm optional) and pull_ohlcv --benchmarks first
# python -m scripts.plot_summary
# python -m scripts.plot_summary --risk 0.02
# saved pngs to data/plots/

def save(fig, out, name):
    fig.tight_layout()
    fig.savefig(out/name, dpi=150)
    plt.close(fig)
    print(f"saved {name}")


# labeled setups for each group + all of them together
def load_groups():
    out = {}
    for g in GROUPS:
        path = PROCESSED_DIR / f"setups_g{g}.parquet"
        if not path.exists():
            print(f"skipping group {g}, run python -m scripts.build_setups --group {g}")
            continue
        d = pd.read_parquet(path)
        out[f"Group {g}"] = d[d["label"].notna()]
    if not out:
        raise SystemExit("no setups files found")
    out["All"] = pd.concat(out.values())
    return out


# value on top of each bar
def bar_labels(ax, bars, fmt):
    for b in bars:
        h = b.get_height()
        ax.annotate(fmt.format(h), (b.get_x() + b.get_width() / 2, h), ha="center",
                    va="bottom" if h >= 0 else "top", fontsize=8)


# detector outcomes by group: target hit, profitable, avg R
def plot_groups(groups, out):
    names = list(groups)
    hit = [d["label"].mean() * 100 for d in groups.values()]
    # >0R, includes time exits in profit
    prof = [(d["ret_R"].astype(float) > 0).mean() * 100 for d in groups.values()]
    avg = [d["ret_R"].astype(float).mean() for d in groups.values()]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))
    x, w = np.arange(len(names)), 0.38
    bar_labels(ax1, ax1.bar(x - w / 2, hit, w, label="hit target (label = win)"), "{:.0f}%")
    bar_labels(ax1, ax1.bar(x + w / 2, prof, w, label="profitable (R > 0)"), "{:.0f}%")
    ax1.set(xticks=x, xticklabels=names, ylabel="% of setups", title="Detector setups by group", ylim=(0, 65))
    ax1.legend()
    bar_labels(ax2, ax2.bar(x, avg, color="tab:green"), "{:+.2f}")
    ax2.axhline(0, color="black", linewidth=0.8)
    ax2.set(xticks=x, xticklabels=names, ylabel="Avg R per trade", title="Average R per setup by group")
    save(fig, out, "summary_groups.png")


# how trades end, and what each kind of exit is worth
def plot_exits(groups, out):
    names = list(groups)
    kinds = [("tp", "target", "tab:green"), ("time", "time limit", "tab:orange"), ("sl", "stop", "tab:red")]
    share = {k: [(d["barrier"] == k).mean() * 100 for d in groups.values()] for k, _, _ in kinds}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))
    bottom = np.zeros(len(names))
    for k, label, c in kinds:
        ax1.bar(names, share[k], bottom=bottom, label=label, color=c)
        for i, v in enumerate(share[k]):
            ax1.text(i, bottom[i] + v / 2, f"{v:.0f}%", ha="center", va="center", fontsize=8, color="white")
        bottom += share[k]
    ax1.set(ylabel="% of setups", title="How setups exit, by group", ylim=(0, 100))
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=3, frameon=False)

    # all groups together, the split by group looks the same
    a = groups["All"]
    r = a.groupby("barrier")["ret_R"].agg(lambda s: s.astype(float).mean())
    p = a.groupby("barrier")["ret_R"].agg(lambda s: (s.astype(float) > 0).mean() * 100)
    bars = ax2.bar([lab for _, lab, _ in kinds], [r.get(k, np.nan) for k, _, _ in kinds], color=[c for _, _, c in kinds])
    for b, (k, _, _) in zip(bars, kinds):
        h = b.get_height()
        ax2.annotate(f"{h:+.2f}R\n{p.get(k, 0):.0f}% profitable", (b.get_x() + b.get_width() / 2, h),
                     ha="center", va="bottom" if h >= 0 else "top", fontsize=8)
    ax2.axhline(0, color="black", linewidth=0.8)
    ax2.set(ylabel="Avg R per trade", title="Average R by exit type (all groups)", ylim=(-1.6, 2.8))
    save(fig, out, "summary_exits.png")


# test period avg R by group: every setup vs model picks
def plot_test_by_group(models, groups_map, thr, out):
    base = next(iter(models.values()))
    grp = base["ticker"].map(groups_map)
    names = [f"Group {g}" for g in GROUPS] + ["All"]

    rows = {"every setup": base}
    for m, p in models.items():
        rows[f"{m} picks"] = p[p["prob"] >= thr]
    fig, ax = plt.subplots(figsize=(10, 4.5))
    x, w = np.arange(len(names)), 0.8 / len(rows)
    for i, (label, t) in enumerate(rows.items()):
        g = t["ticker"].map(groups_map)
        vals = [t.loc[g == n[-1], "ret_R"].mean() for n in names[:-1]] + [t["ret_R"].mean()]
        counts = [int((g == n[-1]).sum()) for n in names[:-1]] + [len(t)]
        bars = ax.bar(x + (i - (len(rows) - 1) / 2) * w, vals, w, label=label)
        # trade count on each bar, small n = noisy
        for b, v, n in zip(bars, vals, counts):
            ax.annotate(f"{v:+.2f}\nn={n}", (b.get_x() + b.get_width() / 2, v), ha="center",
                        va="bottom" if v >= 0 else "top", fontsize=7)
    ax.axhline(0, color="black", linewidth=0.8)
    # room for the labels above/below the tallest bars
    ax.margins(y=0.15)
    ax.set(xticks=x, xticklabels=names, ylabel="Avg R per trade",
           title=f"Test period avg R by group (model picks = score >= {thr})")
    ax.legend()
    print(f"test setups per group: {grp.value_counts().sort_index().to_dict()}")
    save(fig, out, "summary_test_by_group.png")


# account growth over test window, % based so it lines up w/ buy and hold
def plot_test_equity(curves, start, end, risk, out):
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 7), sharex=True, gridspec_kw={"height_ratios": [2, 1]})
    for name, rets in curves.items():
        eq = (1 + rets.fillna(0)).cumprod()
        dd = 1 - eq / eq.cummax()
        ax1.plot(eq.index, (eq - 1) * 100, label=f"{name} ({(eq.iloc[-1] - 1) * 100:+.1f}%)")
        ax2.plot(eq.index, -dd * 100, label=name)
    ax1.axhline(0, color="black", linewidth=0.8)
    ax1.set(ylabel="Return (%)", title=f"Test period, {start:%b %d} to {end:%b %d, %Y} ({risk:.0%} risked per trade)")
    ax1.legend(fontsize=8)
    ax2.set(ylabel="Drawdown (%)", xlabel="Date")
    save(fig, out, "summary_equity_test.png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--risk", type=float, default=0.01, help="fraction of acct risked per trade (1R), same as run_baselines")
    args = ap.parse_args()

    thr = load_yaml("model.yaml")["threshold"]
    tick = load_yaml("tickers.yaml")
    groups_map = {t: str(g) for g, ts in tick["groups"].items() for t in ts}
    out = DATA_DIR /"plots"
    out.mkdir(parents=True, exist_ok=True)

    groups = load_groups()
    plot_groups(groups, out)
    plot_exits(groups, out)

    models = {}
    for m, f in [("XGBoost", "xgb"), ("LightGBM", "lgbm")]:
        p = PROCESSED_DIR / f"{f}_test_preds_gall.parquet"
        if p.exists():
            models[m] = pd.read_parquet(p)
        else:
            print(f"no {p.name}, skipping {m} (python -m scripts.train_{f} --group all)")
    if "XGBoost" not in models:
        raise SystemExit("need xgb test preds for the test window, run python -m scripts.train_xgb --group all")
    plot_test_by_group(models, groups_map, thr, out)

    # same window as run_baselines --test-window
    pt = pd.to_datetime(models["XGBoost"]["signal_time"]).dt.tz_localize(None)
    start, end = pt.min().normalize(), pt.max().normalize()
    setups = pd.read_parquet(PROCESSED_DIR / "setups_gall.parquet")
    # before windowing so equal weight uses the same tickers as run_baselines
    tickers = setups["ticker"].unique().tolist()
    day = pd.to_datetime(setups["signal_time"]).dt.tz_localize(None).dt.normalize()
    setups = setups[(day >= start) & (day <= end)].dropna(subset=["ret_R"])

    now = pd.Timestamp.now(tz=TZ)
    curves = {}
    for b, c in closes_for(tick["benchmarks"], now).items():
        curves[f"buy and hold {b}"] = c[(c.index >= start) & (c.index <= end)].pct_change()
    eqw = pd.DataFrame({t: c.pct_change() for t, c in closes_for(tickers, now).items()})
    # rebalanced daily, same as equal_weight_hold
    curves["equal weight hold"] = eqw[(eqw.index >= start) & (eqw.index <= end)].mean(axis=1, skipna=True)
    curves["every setup"] = detector_daily_returns(setups, args.risk)
    for m, p in models.items():
        picked = setups[setups["setup_id"].isin(p.loc[p["prob"] >= thr, "setup_id"])]
        if len(picked):
            curves[f"{m} picks"] = detector_daily_returns(picked, args.risk)
    plot_test_equity(curves, start, end, args.risk, out)
    print(f"\nall plots in {out}")


if __name__ == "__main__":
    main()
