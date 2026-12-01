from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

from backtest.metrics import TRADING_DAYS

#trade simulation engine that turns a list of trades (each already labeled with its entry/exit times and prices)
#into a simulated ACCOUNT, so results are in % of account instead of R.
# 
#metrics.py / baselines.py add up R. That quietly assumes every trade is taken at full size
#no matter how many are open (the unfiltered detector had 22 open at once = ~9x the account at 1% risk each).
#Here a trade is only taken if the account can hold it, and equity is marked to market every day.

SKIP_REASONS = ["max_positions", "no_buying_power", "too_small", "bad_stop"]
REQUIRED = ["setup_id", "ticker", "entry_time", "exit_time", "entry_price", "stop", "exit_price"]


@dataclass(frozen=True)
class SimConfig:
    initial_equity: float = 100_000.0
    risk_per_trade: float = 0.01 #1R as a fraction of the account (same default as run_baselines)
    max_positions: int | None = 10 #None = no limit
    max_position_pct: float | None = 0.25 #biggest single position as a fraction of the account
    leverage: float | None = 1.0 #total positions / account, 1.0 = no borrowing
    cost_bps: float = 0.0 # per side, commission + slippage
    compound: bool = True # risk a fraction of CURRENT equity (False = of the starting equity)
    min_position_pct: float = 0.005 # skip positions smaller than this fraction of the account

    def uncapped(self):  # the assumption baselines.py makes: no position, size or leverage limits
        return replace(self, max_positions=None, max_position_pct=None, leverage=None)


@dataclass
class SimResult:
    equity: pd.Series #end of day account value, mark to market
    daily_returns: pd.Series
    exposure: pd.Series #end of day positions / account
    taken: pd.DataFrame #trades that were taken, with size and pnl
    skipped: pd.DataFrame #trades that did not fit, with the reason
    stats: dict
    config: SimConfig


#tz-aware (or not) timestamps -> plain local time
def _naive(s): 
    s = pd.to_datetime(s)
    return s.dt.tz_localize(None) if s.dt.tz is not None else s


#validates columns, drops trades with no outcome yet (pending), plain timestamps, sorted by entry
def prepare_trades(trades):
    missing = [c for c in REQUIRED if c not in trades.columns]
    if missing:
        raise ValueError(f"trades need columns {missing}")
    t = trades.copy()
    if "prob" not in t.columns:
        t["prob"] = 0.0
    t["prob"] = t["prob"].fillna(0.0).astype(float)
    t = t.dropna(subset=["entry_time", "exit_time", "entry_price", "stop", "exit_price"])
    if t.empty:
        return t.reset_index(drop=True)
    t["entry_time"], t["exit_time"] = _naive(t["entry_time"]), _naive(t["exit_time"])
    return t.sort_values(["entry_time", "ticker"]).reset_index(drop=True)


#daily returns -> summary. same formulas as backtest.baselines (sharpe = mean / sd * sqrt(252)).
#cagr is left empty for windows under a year, annualising a few months is misleading
def perf_stats(rets):
    rets = rets.dropna()
    nan = {"days": 0, "total_return": np.nan, "cagr": np.nan, "sharpe": np.nan, "max_dd": np.nan}
    if len(rets) == 0:
        return nan
    eq = np.r_[1.0, (1 + rets).cumprod().to_numpy()]
    dd = 1 - eq / np.maximum.accumulate(eq)
    years = len(rets) / TRADING_DAYS
    sd = rets.std() if len(rets) > 1 else 0
    return {
        "days": len(rets),
        "total_return": float(eq[-1] - 1),
        "cagr": float(eq[-1] ** (1 / years) - 1) if years >= 1 else np.nan,
        "sharpe": float(rets.mean() / sd * np.sqrt(TRADING_DAYS)) if sd > 0 else np.nan,
        "max_dd": float(dd.max()), #fraction of the peak
    }


#pass 1: walk entries/exits in time order, decide which trades fit and how big they are
def _select(t, cfg):
    n = len(t)
    tick = t["ticker"].astype(str).to_numpy()
    entry_p, stop, exit_p = (t[c].to_numpy(float) for c in ["entry_price", "stop", "exit_price"])
    prob = t["prob"].to_numpy(float)
    events = [(t["entry_time"].iat[i], 1, -prob[i], tick[i], i) for i in range(n)]
    events += [(t["exit_time"].iat[i], 0, 0.0, tick[i], i) for i in range(n)]
    events.sort(key=lambda e: e[:4])  # exits (0) before entries (1) at the same time

    cost = cfg.cost_bps / 1e4
    equity, gross, max_open = cfg.initial_equity, 0.0, 0 #equity = starting + realised pnl
    open_pos, taken, skipped = {}, {}, {}
    for _, kind, _, _, i in events:
        if kind == 0:  # exit
            p = open_pos.pop(i, None)
            if p is None: #was never taken
                continue
            gross -= p["notional"]
            exit_cost = p["shares"] * exit_p[i] * cost
            pnl = p["shares"] * (exit_p[i] - entry_p[i]) - p["entry_cost"] - exit_cost
            equity += pnl
            p.update(exit_cost=exit_cost, pnl=pnl)
            continue

        per_share_risk = entry_p[i] - stop[i]
        if not (per_share_risk > 0 and entry_p[i] > 0 and equity > 0):
            skipped[i] = "bad_stop"
            continue
        if cfg.max_positions is not None and len(open_pos) >= cfg.max_positions:
            skipped[i] = "max_positions"
            continue
        base = equity if cfg.compound else cfg.initial_equity
        wanted = cfg.risk_per_trade * base / per_share_risk * entry_p[i] #position size that risks exactly 1R
        notional = wanted
        if cfg.max_position_pct is not None:
            notional = min(notional, cfg.max_position_pct * equity)
        if cfg.leverage is not None:
            room = cfg.leverage * equity - gross
            if room <= 0:
                skipped[i] = "no_buying_power"
                continue
            notional = min(notional, room)
        if notional < cfg.min_position_pct * equity:
            skipped[i] = "too_small"
            continue

        shares = notional / entry_p[i]
        p = {"shares": shares, "notional": notional, "entry_cost": notional * cost,
             "risk_dollars": shares * per_share_risk, "size_pct": notional / equity,
             "scaled_down": bool(notional < wanted * (1 - 1e-9))}
        open_pos[i] = taken[i] = p
        gross += notional
        max_open = max(max_open, len(open_pos))
    return taken, skipped, max_open


def _day_index(taken, start, end):
    lo, hi = [], []
    if start is not None:
        lo.append(pd.Timestamp(start).normalize())
    if end is not None:
        hi.append(pd.Timestamp(end).normalize())
    if not taken.empty:
        lo.append(taken["entry_time"].min().normalize())
        hi.append(taken["exit_time"].max().normalize())
    if not lo or not hi:
        return pd.DatetimeIndex([], dtype="datetime64[ns]")
    return pd.bdate_range(min(lo), max(hi)).astype("datetime64[ns]")


def _daily_close(closes, ticker, days):
    c = None if closes is None else closes.get(ticker)
    if c is None or len(c) == 0:
        return None
    c = c.sort_index()
    c.index = pd.DatetimeIndex(c.index).astype("datetime64[ns]")
    return c.reindex(c.index.union(days)).ffill().reindex(days).to_numpy(float)


#pass 2: cash + positions valued at each day's close (entry price if no close is available)
def _daily_equity(taken, cfg, closes, days):
    n = len(days)
    flow, pos_value = np.zeros(n), np.zeros(n)
    cache = {}
    for r in taken.itertuples():
        ei = min(days.searchsorted(r.entry_time.normalize()), n - 1)
        xi = min(days.searchsorted(r.exit_time.normalize()), n - 1)
        flow[ei] -= r.shares * r.entry_price + r.entry_cost
        flow[xi] += r.shares * r.exit_price - r.exit_cost
        #held over at least one close: open at the end of days ei .. xi-1
        if xi > ei:
            if r.ticker not in cache:
                cache[r.ticker] = _daily_close(closes, r.ticker, days)
            px = cache[r.ticker]
            px = np.full(n, r.entry_price) if px is None else np.where(np.isnan(px), r.entry_price, px)
            pos_value[ei:xi] += r.shares * px[ei:xi]
    cash = cfg.initial_equity + np.cumsum(flow)
    equity = pd.Series(cash + pos_value, index=days)
    exposure = pd.Series(pos_value / equity.to_numpy(), index=days)
    return equity, exposure


#trades: DataFrame with setup_id, ticker, entry_time, exit_time, entry_price, stop, exit_price
#(+ optional prob, ret_R, label). closes: {ticker: daily close Series} for mark to market.
# start/end: the window to report on (use the same one for every strategy so curves line up)
def simulate(trades, cfg=None, closes=None, start=None, end=None):
    cfg = cfg or SimConfig()
    t = prepare_trades(trades)
    taken_d, skipped_d, max_open = _select(t, cfg) if len(t) else ({}, {}, 0)

    idx = sorted(taken_d)
    taken = t.iloc[idx].copy()
    for col in ["shares", "notional", "entry_cost", "exit_cost", "pnl", "risk_dollars", "size_pct", "scaled_down"]:
        taken[col] = [taken_d[i][col] for i in idx]
    taken["r_realized"] = taken["pnl"] / taken["risk_dollars"] if len(taken) else []
    taken = taken.reset_index(drop=True)
    skipped = t.iloc[sorted(skipped_d)].copy()
    skipped["reason"] = [skipped_d[i] for i in sorted(skipped_d)]
    skipped = skipped.reset_index(drop=True)

    days = _day_index(taken, start, end)
    if len(days):
        equity, exposure = _daily_equity(taken, cfg, closes, days) if len(taken) else (
            pd.Series(cfg.initial_equity, index=days), pd.Series(0.0, index=days))
        daily = equity / equity.shift(1).fillna(cfg.initial_equity) - 1
    else:
        equity = exposure = daily = pd.Series(dtype=float)

    stats = perf_stats(daily)
    stats.update({
        "trades_taken": len(taken), "trades_skipped": len(skipped),
        **{f"skipped_{r}": int((skipped["reason"] == r).sum()) if len(skipped) else 0 for r in SKIP_REASONS},
        "win_rate": float((taken["pnl"] > 0).mean()) if len(taken) else np.nan, #closed in profit after costs
        "target_rate": float(taken["label"].mean()) if len(taken) and "label" in taken else np.nan,
        "avg_R": float(taken["r_realized"].mean()) if len(taken) else np.nan,
        "avg_size_pct": float(taken["size_pct"].mean()) if len(taken) else np.nan,
        "total_costs": float((taken["entry_cost"] + taken["exit_cost"]).sum()) if len(taken) else 0.0,
        "max_open": max_open,
        "avg_exposure": float(exposure.mean()) if len(exposure) else np.nan,
        "max_exposure": float(exposure.max()) if len(exposure) else np.nan,
    })
    return SimResult(equity, daily, exposure, taken, skipped, stats, cfg)
