import argparse
import json
from dataclasses import asdict, replace

import numpy as np
import pandas as pd

from backtest.baselines import daily_closes
from backtest.simulator import SimConfig, perf_stats, simulate
from common.config import PROCESSED_DIR, load_strategy, load_yaml, tickers_for
from data_collection.ohlcv import TZ, drop_incomplete, load_cached_hourly, resample_4h

# trade simulation backtest: every setup vs the model's picks, simulated as a real account (backtest/simulator.py),
# next to buy and hold. results go to data/processed/backtest_*_{tag}.* and are shown by dashboard/pages/1_Backtest.py
#
# needs build_setups + a trained model first (train_xgb and/or train_lgbm; walk_forward_* for --source wf)
# python -m scripts.run_backtest --group all                      <- held out test set (same rows as train_xgb)
# python -m scripts.run_backtest --group all --source wf          <- walk forward predictions, ~1000 setups, longer period
# python -m scripts.run_backtest --group all --subset 2           <- only group 2 (or any single group)'s tickers (model still trained on all)
# python -m scripts.run_backtest --group all --cost-bps 5         <- 5 bps per side commission + slippage
# settings (risk, position limits...) are the backtest: block in strategy.yaml, defaults in SimConfig if it is missing

NEEDED = ["setup_id", "ticker", "entry_time", "exit_time", "entry_price", "stop", "exit_price", "ret_R", "label", "barrier"]
STAT_COLS = ["trades_taken", "trades_skipped", "total_return", "sharpe", "max_dd", "avg_R", "win_rate", "avg_exposure", "max_open"]


def naive(s): #tz-aware (or not) timestamps -> plain local time
    s = pd.to_datetime(s)
    return s.dt.tz_localize(None) if s.dt.tz is not None else s


def load_universe(group, subset=None): #every closed trade in setups_g{group}, optionally one ticker group
    s = pd.read_parquet(PROCESSED_DIR / f"setups_g{group}.parquet")
    s = s[[c for c in NEEDED if c in s.columns]].dropna(subset=["ret_R", "exit_time"])
    return s[s["ticker"].isin(tickers_for(subset))] if subset else s


def load_probs(model, source, group, wf_tag, wf_features): #setup_id + prob for one model, None if not trained yet
    if source == "test":
        path = PROCESSED_DIR / f"{model}_test_preds_g{group}.parquet"
    else:
        path = PROCESSED_DIR / f"{'wf_preds' if model == 'xgb' else 'wf_lgbm_preds'}_{wf_tag}.parquet"
    if not path.exists():
        print(f"{model}: no {path.name}, skipping (run its train / walk_forward script first)")
        return None
    p = pd.read_parquet(path)
    if "features" in p.columns: #walk forward files hold every feature set
        have = sorted(p["features"].unique())
        p = p[p["features"] == wf_features]
        if p.empty:
            raise SystemExit(f"{path.name} has no feature set '{wf_features}', it has {have}")
    return p[["setup_id", "prob"]].drop_duplicates("setup_id")


def load_closes(tickers, now): #daily closes from the cached 1h bars (for mark to market + buy and hold)
    out = {}
    for t in sorted(set(tickers)):
        h = load_cached_hourly(t)
        if h.empty:
            print(f"{t} not cached, run python -m scripts.pull_ohlcv --benchmarks")
            continue
        out[t] = daily_closes(drop_incomplete(resample_4h(h), now))
    return out


def benchmark_returns(closes, names, eqw_tickers, start, end): #same windowing as backtest.baselines
    def window(c):
        return c[(c.index >= start) & (c.index <= end)]
    out = {f"buy_hold_{b}": window(closes[b]).pct_change().dropna() for b in names if b in closes}
    have = {t: closes[t] for t in eqw_tickers if t in closes}
    if have:
        out["buy_hold_eqw"] = window(pd.DataFrame({t: c.pct_change() for t, c in have.items()}).mean(axis=1, skipna=True)).dropna()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", default="all", help="which setups_g / preds files: 1, 2, 3 or all")
    ap.add_argument("--source", default="test", choices=["test", "wf"], help="held out test set or walk forward predictions")
    ap.add_argument("--wf-tag", default=None, help="walk forward file tag, default g{group}_compare")
    ap.add_argument("--wf-features", default="all", help="feature set inside the walk forward files")
    ap.add_argument("--models", default="xgb,lgbm", help="comma list, a missing one is skipped")
    ap.add_argument("--threshold", type=float, default=None, help="score cutoff, default = model.yaml")
    ap.add_argument("--subset", default=None, help="only this ticker group's trades, e.g. 2")
    ap.add_argument("--risk", type=float, default=None, help="fraction of account risked per trade (1R)")
    ap.add_argument("--max-positions", type=int, default=None)
    ap.add_argument("--leverage", type=float, default=None)
    ap.add_argument("--cost-bps", type=float, default=None, help="per side, commission + slippage")
    args = ap.parse_args()

    bt = load_strategy().get("backtest", {})
    cfg = SimConfig(**{k: v for k, v in bt.items() if k in SimConfig.__dataclass_fields__})
    for field, val in [("risk_per_trade", args.risk), ("max_positions", args.max_positions),
                       ("leverage", args.leverage), ("cost_bps", args.cost_bps)]:
        if val is not None:
            cfg = replace(cfg, **{field: val})
    thr = args.threshold if args.threshold is not None else load_yaml("model.yaml")["threshold"]
    wf_tag = args.wf_tag or f"g{args.group}_compare"

    #which rows: only setups EVERY loaded model scored, so all strategies trade the same universe
    probs = {m: load_probs(m, args.source, args.group, wf_tag, args.wf_features) for m in args.models.split(",")}
    probs = {m: p for m, p in probs.items() if p is not None}
    if not probs:
        raise SystemExit("no model predictions found, run train_xgb / train_lgbm (or the walk_forward scripts) first")
    sizes = {m: len(p) for m, p in probs.items()}
    ids = set.intersection(*(set(p["setup_id"]) for p in probs.values()))
    if len(set(sizes.values())) > 1 or len(ids) != max(sizes.values()):
        print(f"warning: models scored different setups {sizes}, using the {len(ids)} they share")
    universe = load_universe(args.group, args.subset)
    universe = universe[universe["setup_id"].isin(ids)]
    if universe.empty:
        raise SystemExit("no trades left, check --group / --subset and that build_setups was rerun after training")

    start = naive(universe["entry_time"]).min().normalize()
    end = naive(universe["exit_time"]).max().normalize()
    print(f"{len(universe)} trades, {start:%Y-%m-%d} to {end:%Y-%m-%d}, score cutoff {thr:g}"
          + (f", group {args.subset} tickers only" if args.subset else ""))

    now = pd.Timestamp.now(tz=TZ)
    bench_names = load_yaml("tickers.yaml")["benchmarks"]
    eqw = tickers_for(args.subset) if args.subset else tickers_for("all")
    closes = load_closes(set(universe["ticker"]) | set(bench_names) | set(eqw), now)

    strategies = {"every_setup": universe}
    for m, p in probs.items():
        picked = universe.merge(p, on="setup_id")
        strategies[f"{m}_p>={thr:g}"] = picked[picked["prob"] >= thr]
    scenarios = {"capital_limited": cfg, "uncapped": cfg.uncapped()}

    days = pd.bdate_range(start, end).astype("datetime64[ns]")
    rows, curves, logs = [], {}, []
    for sc_name, sc_cfg in scenarios.items():
        for name, tr in strategies.items():
            res = simulate(tr, sc_cfg, closes, start, end)
            rows.append({"strategy": name, "scenario": sc_name, **res.stats})
            curves[f"{name}|{sc_name}"] = (res.equity / sc_cfg.initial_equity).reindex(days).ffill()
            keep = ["setup_id", "ticker", "entry_time", "exit_time", "entry_price", "exit_price", "ret_R", "prob"]
            for status, df in [("taken", res.taken), ("skipped", res.skipped)]:
                part = df[[c for c in keep + ["shares", "size_pct", "pnl", "r_realized", "reason"] if c in df.columns]].copy()
                logs.append(part.assign(strategy=name, scenario=sc_name, status=status))
    for name, r in benchmark_returns(closes, bench_names, eqw, start, end).items():
        rows.append({"strategy": name, "scenario": "benchmark", **perf_stats(r)})
        curves[f"{name}|benchmark"] = (1 + r).cumprod().reindex(days).ffill().fillna(1.0)

    summary = pd.DataFrame(rows)
    tag = f"{args.source}_g{args.group}" + (f"_{args.wf_features.replace('+', '')}" if args.source == "wf" else "") \
        + (f"_sub{args.subset}" if args.subset else "")
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    summary.to_csv(PROCESSED_DIR / f"backtest_summary_{tag}.csv", index=False)
    eq = pd.DataFrame(curves)
    eq.index.name = "date"
    eq.reset_index().to_parquet(PROCESSED_DIR / f"backtest_equity_{tag}.parquet", index=False)
    pd.concat(logs, ignore_index=True).to_parquet(PROCESSED_DIR / f"backtest_trades_{tag}.parquet", index=False)
    with open(PROCESSED_DIR / f"backtest_settings_{tag}.json", "w", encoding="utf-8") as f:
        json.dump({"args": vars(args), "threshold": thr, "window": [f"{start:%Y-%m-%d}", f"{end:%Y-%m-%d}"],
                   "trades_in_universe": len(universe), "models": list(probs),
                   "capital_limited": asdict(cfg), "uncapped": asdict(cfg.uncapped())}, f, indent=2, default=float)

    show = summary.set_index(["scenario", "strategy"])[[c for c in STAT_COLS if c in summary.columns]]
    print("\n" + show.round(3).to_string())
    print(f"\nsaved backtest_*_{tag} to {PROCESSED_DIR}")
    print("returns are fractions of the account (0.12 = 12%). capital_limited = position + leverage limits, "
          "uncapped = the no-limit assumption of run_baselines. max_dd / total_return of buy and hold use the same window")


if __name__ == "__main__":
    main()
