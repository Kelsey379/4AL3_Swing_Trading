import argparse
import io
import time
import pandas as pd
import requests
import yaml

from common.config import CONFIG_DIR, PROCESSED_DIR, load_strategy, load_yaml, tickers_for
from data_collection.ohlcv import load_or_update
from scripts.build_setups import build

# EXPERIMENT (branch experiment/new-target): more data by using every s&p 500 ticker + our 76
# saves setups_gsp500.parquet so the normal scripts work w/ --group sp500
# python -m scripts.experiment_sp500 --list     <- get the ticker list (wikipedia), saves config/sp500.yaml
# python -m scripts.experiment_sp500 --pull     <- 1h bars from yahoo, skips tickers already cached + current
# python -m scripts.experiment_sp500 --build    <- detector + labels + tech features for all of them

WIKI = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"


def sp500_tickers():
    path = CONFIG_DIR / "sp500.yaml"
    return load_yaml("sp500.yaml")["tickers"] if path.exists() else []


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--pull", action="store_true")
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--pause", type=float, default=0.5)
    args = ap.parse_args()

    if args.list:
        html = requests.get(WIKI, headers={"User-Agent": "4al3-swing-trading-coursework"}, timeout=30).text
        syms = pd.read_html(io.StringIO(html))[0]["Symbol"].str.replace(".", "-", regex=False)  # BRK.B -> BRK-B for yahoo
        ours = tickers_for("all")
        allt = ours + sorted(set(syms) - set(ours))
        with open(CONFIG_DIR / "sp500.yaml", "w", encoding="utf-8") as f:
            f.write("# experiment only: our 76 tickers + s&p 500 (wikipedia, pulled " + f"{pd.Timestamp.now():%Y-%m-%d})\n")
            yaml.safe_dump({"tickers": allt}, f, default_flow_style=None, width=110)
        print(f"{len(syms)} s&p 500 + {len(ours)} ours = {len(allt)} tickers")

    tickers = sp500_tickers()
    cfg = load_strategy()
    now = pd.Timestamp.now(tz="America/New_York")

    if args.pull:
        days = cfg["data"]["lookback_days"] + cfg["data"]["warmup_days"]
        bad = []
        for i, t in enumerate(tickers, 1):
            h = load_or_update(t, days, now=now)
            if h.empty:
                bad.append(t)
            if i % 25 == 0:
                print(f"{i}/{len(tickers)} pulled")
            time.sleep(args.pause)
        print(f"done, {len(bad)} empty: {', '.join(bad)}")

    if args.build:
        out = build(tickers, cfg, now)
        path = PROCESSED_DIR / "setups_gsp500.parquet"
        out.to_parquet(path, index=False)
        print(f"{len(out)} setups from {out['ticker'].nunique()} tickers -> {path}")
        print(f"{out['label'].notna().sum()} labeled, {out['label'].mean():.1%} hit target, {(out['ret_R'] > 0).mean():.1%} profitable")


if __name__ == "__main__":
    main()
