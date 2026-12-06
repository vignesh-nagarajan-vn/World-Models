"""Centralized-exchange prices and depth for D1.

Source: Binance's public market-data dump (data.binance.vision), monthly kline files
per spot pair, 2017 onward, no account. Binance is the largest spot venue by volume
over 2019 to 2024 and lists every volatile collateral asset of Aave v2 and Compound v2.
Quotes are in USDT; Coinbase's public candles (USDT-USD, and the USD books of the
same assets) convert them to USD and cross-check them. Assets neither venue lists
are left to the on-chain oracle series of the replay, and are flagged as such.

Outputs (in --out):
  raw/binance/<PAIR>/<PAIR>-<interval>-<YYYY-MM>.zip   downloaded as is, kept for reproducibility
  raw/coinbase/<PRODUCT>-<granularity>.csv.gz
  hourly_pairs.parquet ts (UTC hour), pair, open, high, low, close, volume, quote_volume, taker_buy_base, trades:
                       the Binance 1h klines of every pair, before the asset map and USD conversion
  hourly.parquet       asset, ts (UTC hour), pair, source, close_quote, close_usd, volume_base, quote_volume
  daily.csv.gz         asset, date, close_usd, open_usd, high_usd, low_usd, usd_volume, source
  depth_daily.csv.gz   asset, date, kyle_lambda (log price per unit base, from 1m klines), kyle_se,
                       amihud (mean |r| per USD traded), usd_volume, minutes, half_spread_proxy
  usdt_usd_hourly.csv  the USDT/USD rate used for conversion, with its source
  coverage.md          what each asset maps to, first and last day, missing months, cross-check errors
  crosscheck_coinbase.csv, crosscheck_coinbase_by_year.csv   the Coinbase cross-check per asset, and per asset and year
  manifest.json        pairs, products, missing months, run time

Depth. Kyle's lambda per pair-day is the slope of the regression of one-minute log
returns on signed order flow q = 2 * taker-buy base volume - base volume (net
buyer-initiated volume), with heteroskedasticity-robust standard errors. It is the
exchange's one-minute price impact per unit of base asset (total impact: permanent plus
transient), which bounds the psi of M3 Proposition P2 from above once multiplied by the
reference pool reserve X_0 (flow in P2 is sold / X_0); see wmcredit/eval/exchange_depth.py. The Amihud
ratio is reported next to it as the standard liquidity cross-check.

Run:  python exchange_prices.py --out DIR [--start 2019-05 --end 2024-12] [--no-minute]
Resumable: existing raw files are not downloaded again.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import datetime as dt
import gzip
import io
import json
import os
import sys
import time
import zipfile

import numpy as np
import pandas as pd
import requests

BINANCE = "https://data.binance.vision/data/spot/monthly/klines/{pair}/{interval}/{pair}-{interval}-{month}.zip"
COINBASE = "https://api.exchange.coinbase.com/products/{product}/candles"
HEADERS = {"User-Agent": "wm-d1-prices/1.0"}

# asset -> (binance pair, how the pair maps to the asset's USDT price, note)
#   "direct": asset is base, quote USDT               price = close
#   "inverse": asset is quote, base is USDT           price = 1 / close
#   "via_btc": asset/BTC pair, multiplied by BTCUSDT  price = close * BTCUSDT
BINANCE_MAP = {
    "WETH": ("ETHUSDT", "direct", "ETH; WETH is 1:1"), "ETH": ("ETHUSDT", "direct", ""),
    "WBTC": ("BTCUSDT", "direct", "BTC; WBTC trades at par except brief 2022-11 discount, see oracle"),
    "LINK": ("LINKUSDT", "direct", ""), "UNI": ("UNIUSDT", "direct", ""), "AAVE": ("AAVEUSDT", "direct", ""),
    "SNX": ("SNXUSDT", "direct", ""), "YFI": ("YFIUSDT", "direct", ""), "MKR": ("MKRUSDT", "direct", ""),
    "BAT": ("BATUSDT", "direct", ""), "ZRX": ("ZRXUSDT", "direct", ""), "REN": ("RENUSDT", "direct", ""),
    "KNC": ("KNCUSDT", "direct", "KNC (new token from 2020-07); the Aave reserve is the legacy KNC"),
    "MANA": ("MANAUSDT", "direct", ""), "ENJ": ("ENJUSDT", "direct", ""), "CRV": ("CRVUSDT", "direct", ""),
    "BAL": ("BALUSDT", "direct", ""), "SUSHI": ("SUSHIUSDT", "direct", "xSUSHI = SUSHI times the SushiBar rate from chain logs"),
    "COMP": ("COMPUSDT", "direct", ""), "ONE_INCH": ("1INCHUSDT", "direct", ""), "ENS": ("ENSUSDT", "direct", ""),
    "CVX": ("CVXUSDT", "direct", ""), "REP": ("REPUSDT", "direct", "REP v1 / v2 (cREP)"), "FIL": ("FILUSDT", "direct", "renFIL tracks FIL"),
    "sUSD": ("SUSDBTC", "via_btc", "SUSD/BTC until delisting"),
    "USDC": ("USDCUSDT", "direct", ""), "BUSD": ("BUSDUSDT", "direct", ""), "TUSD": ("TUSDUSDT", "direct", ""),
    "USDP": ("USDPUSDT", "direct", ""), "DAI": ("USDTDAI", "inverse", "USDT quoted in DAI"), "UST": ("USTUSDT", "direct", "Terra UST, 2022"),
    "USDT": (None, "one", "the quote currency; USD value from Coinbase USDT-USD"),
}
# Coinbase USD products used for the USD leg and the cross-check (hourly)
COINBASE_PRODUCTS = ["USDT-USD", "ETH-USD", "BTC-USD", "DAI-USD", "GUSD-USD", "RAI-USD", "LINK-USD", "UNI-USD", "AAVE-USD",
                     "SNX-USD", "YFI-USD", "MKR-USD", "BAT-USD", "ZRX-USD", "REN-USD", "KNC-USD", "MANA-USD", "ENJ-USD",
                     "CRV-USD", "BAL-USD", "SUSHI-USD", "COMP-USD", "1INCH-USD", "ENS-USD", "CVX-USD"]
COINBASE_ONLY = {"GUSD": "GUSD-USD", "RAI": "RAI-USD"}   # assets Binance never listed but Coinbase did
# assets with no exchange listing on either venue: the replay's oracle series stands in, flagged
ORACLE_ONLY = ["FRAX", "FEI", "LUSD", "AMPL", "DPI", "SAI", "stETH", "xSUSHI", "renFIL"]
MINUTE_PAIRS = sorted({p for a, (p, how, _) in BINANCE_MAP.items() if p and how == "direct" and a not in ("USDC", "BUSD", "TUSD", "USDP", "UST")})
# the asset a depth row is filed under; ETHUSDT and BTCUSDT serve the wrapped tokens the protocols hold
DEPTH_ASSET = {"ETHUSDT": "WETH", "BTCUSDT": "WBTC"}

KLINE_COLS = ["open_time", "open", "high", "low", "close", "volume", "close_time", "quote_volume", "trades",
              "taker_buy_base", "taker_buy_quote", "ignore"]


def months(start: str, end: str):
    y, m = map(int, start.split("-")); ye, me = map(int, end.split("-"))
    while (y, m) <= (ye, me):
        yield f"{y:04d}-{m:02d}"
        m += 1
        if m == 13:
            y, m = y + 1, 1


def fetch(url: str, path: str, retries: int = 4) -> str | None:
    """Download to path unless present; returns 'ok', 'missing' (404) or raises."""
    if os.path.exists(path):
        return "ok"
    for i in range(retries):
        try:
            r = requests.get(url, headers=HEADERS, timeout=120)
        except requests.RequestException:
            time.sleep(2 ** i); continue
        if r.status_code == 404:
            return "missing"
        if r.status_code == 200:
            tmp = path + ".part"
            with open(tmp, "wb") as f:
                f.write(r.content)
            os.replace(tmp, path)
            return "ok"
        time.sleep(2 ** i)
    raise RuntimeError(f"failed {url}")


def read_klines(path: str) -> pd.DataFrame:
    with zipfile.ZipFile(path) as z:
        name = z.namelist()[0]
        df = pd.read_csv(io.BytesIO(z.read(name)), header=None)
    if df.iloc[0, 0] == "open_time":        # some newer files carry a header
        df = df.iloc[1:].reset_index(drop=True)
    df = df.iloc[:, :12]; df.columns = KLINE_COLS
    df = df.astype({c: float for c in KLINE_COLS if c not in ("open_time", "close_time", "trades")})
    t = pd.to_numeric(df["open_time"])
    t = np.where(t > 1e14, t // 1000, t)     # microseconds in 2025+ files
    df["ts"] = pd.to_datetime(t, unit="ms", utc=True)
    return df


def download_binance(raw: str, pairs: list, interval: str, start: str, end: str, workers: int = 8) -> dict:
    jobs = []
    for pair in pairs:
        d = os.path.join(raw, "binance", pair); os.makedirs(d, exist_ok=True)
        for mo in months(start, end):
            jobs.append((pair, mo, BINANCE.format(pair=pair, interval=interval, month=mo), os.path.join(d, f"{pair}-{interval}-{mo}.zip")))
    status = {}
    with cf.ThreadPoolExecutor(workers) as ex:
        futs = {ex.submit(fetch, u, p): (pair, mo) for pair, mo, u, p in jobs}
        for f in cf.as_completed(futs):
            status[futs[f]] = f.result()
    return status


COINBASE_FAILED = []     # (product, start, end) of chunks that failed five times; reported in coverage.md


def coinbase_candles(product: str, granularity: int, start: dt.datetime, end: dt.datetime) -> pd.DataFrame:
    """Public candles, at most 300 per call: [time, low, high, open, close, volume]. A chunk that fails five
    times is recorded in COINBASE_FAILED and left as a gap (the cross-check and the USDT/USD series skip it)."""
    rows = []
    step = dt.timedelta(seconds=granularity * 300)
    t = start
    while t < end:
        t2 = min(t + step, end)
        ok = False
        for i in range(5):
            try:
                r = requests.get(COINBASE.format(product=product), params={"granularity": granularity, "start": t.isoformat(), "end": t2.isoformat()},
                                 headers=HEADERS, timeout=60)
                if r.status_code == 200:
                    rows.extend(r.json()); ok = True; break
                if r.status_code == 404:
                    return pd.DataFrame(columns=["ts", "low", "high", "open", "close", "volume"])
                time.sleep(1 + i)
            except requests.RequestException:
                time.sleep(1 + i)
        if not ok:
            COINBASE_FAILED.append((product, t.isoformat(), t2.isoformat()))
        t = t2
        time.sleep(0.12)     # public rate limit is 10 requests per second
    if not rows:
        return pd.DataFrame(columns=["ts", "low", "high", "open", "close", "volume"])
    df = pd.DataFrame(rows, columns=["time", "low", "high", "open", "close", "volume"]).drop_duplicates("time").sort_values("time")
    df["ts"] = pd.to_datetime(df["time"], unit="s", utc=True)
    return df.drop(columns="time")


def kyle_lambda(df: pd.DataFrame) -> dict:
    """Per day: slope of 1-minute log return on signed base volume, robust SE; Amihud."""
    p = df["close"].to_numpy(float)
    ok = p > 0
    if ok.sum() < 200:
        return {}
    r = np.diff(np.log(p[ok]))
    q = (2.0 * df["taker_buy_base"].to_numpy(float) - df["volume"].to_numpy(float))[ok][1:]
    usd = df["quote_volume"].to_numpy(float)[ok][1:]
    m = np.isfinite(r) & np.isfinite(q)
    r, q, usd = r[m], q[m], usd[m]
    if len(r) < 200 or q.std() == 0:
        return {}
    X = np.column_stack([np.ones_like(q), q])
    beta, *_ = np.linalg.lstsq(X, r, rcond=None)
    e = r - X @ beta
    XtX_inv = np.linalg.inv(X.T @ X)
    V = XtX_inv @ (X.T * (e ** 2)) @ X @ XtX_inv          # HC0
    amihud = float(np.mean(np.abs(r[usd > 0]) / usd[usd > 0])) if (usd > 0).any() else np.nan
    hl = (df["high"].to_numpy(float) / df["low"].to_numpy(float))[ok]
    return {"kyle_lambda": float(beta[1]), "kyle_se": float(np.sqrt(V[1, 1])), "amihud": amihud,
            "usd_volume": float(usd.sum()), "minutes": int(len(r)), "half_spread_proxy": float(np.median(np.log(hl)) / 2)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--start", default="2019-05")
    ap.add_argument("--end", default="2024-12")
    ap.add_argument("--no-minute", action="store_true", help="skip the 1-minute files (depth)")
    ap.add_argument("--no-coinbase", action="store_true")
    ap.add_argument("--reuse-depth", action="store_true", help="keep an existing depth_daily.csv.gz instead of recomputing it from the 1-minute files")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    raw = os.path.join(a.out, "raw"); os.makedirs(raw, exist_ok=True)
    log = lambda m: print(f"[{dt.datetime.utcnow():%H:%M:%S}] {m}", flush=True)

    pairs = sorted({p for p, _, _ in BINANCE_MAP.values() if p} | {"BTCUSDT"})
    log(f"binance 1h: {len(pairs)} pairs, {len(list(months(a.start, a.end)))} months")
    st = download_binance(raw, pairs, "1h", a.start, a.end, a.workers)
    missing = sorted(k for k, v in st.items() if v == "missing")
    log(f"binance 1h done: {sum(v == 'ok' for v in st.values())} files, {len(missing)} months missing")

    # hourly table
    rows = []
    for pair in pairs:
        d = os.path.join(raw, "binance", pair)
        frames = [read_klines(os.path.join(d, f)) for f in sorted(os.listdir(d)) if f.endswith(".zip") and "-1h-" in f]
        if not frames:
            continue
        df = pd.concat(frames).drop_duplicates("ts").sort_values("ts")
        df["pair"] = pair
        rows.append(df[["ts", "pair", "open", "high", "low", "close", "volume", "quote_volume", "taker_buy_base", "trades"]])
    hourly_pairs = pd.concat(rows, ignore_index=True)
    hourly_pairs.to_parquet(os.path.join(a.out, "hourly_pairs.parquet"), index=False)
    log(f"hourly pair table: {len(hourly_pairs)} rows")

    # Coinbase
    cb = {}
    if not a.no_coinbase:
        d = os.path.join(raw, "coinbase"); os.makedirs(d, exist_ok=True)
        y0, m0 = map(int, a.start.split("-")); y1, m1 = map(int, a.end.split("-"))
        t0 = dt.datetime(y0, m0, 1, tzinfo=dt.timezone.utc)
        t1 = (dt.datetime(y1 + (m1 == 12), (m1 % 12) + 1, 1, tzinfo=dt.timezone.utc))
        for prod in COINBASE_PRODUCTS:
            path = os.path.join(d, f"{prod}-3600.csv.gz")
            if os.path.exists(path):
                cb[prod] = pd.read_csv(path, parse_dates=["ts"])
            else:
                df = coinbase_candles(prod, 3600, t0, t1)
                df.to_csv(path, index=False, compression="gzip")
                cb[prod] = df
            log(f"coinbase {prod}: {len(cb[prod])} hours")

    # USDT/USD hourly: Coinbase USDT-USD where it exists, else Coinbase ETH-USD / Binance ETHUSDT, else 1
    eth_b = hourly_pairs[hourly_pairs.pair == "ETHUSDT"].set_index("ts")["close"]
    usdt = pd.Series(1.0, index=eth_b.index, name="usdt_usd"); src = pd.Series("assumed_1", index=eth_b.index)
    if "ETH-USD" in cb and len(cb["ETH-USD"]):
        eth_c = cb["ETH-USD"].set_index("ts")["close"].reindex(eth_b.index)
        ratio = (eth_c / eth_b).rolling(24, min_periods=6).median()          # trailing, so no hour uses later prices
        m = ratio.notna(); usdt[m] = ratio[m]; src[m] = "coinbase_eth_usd/binance_ethusdt"
    if "USDT-USD" in cb and len(cb["USDT-USD"]):
        u = cb["USDT-USD"].set_index("ts")["close"].reindex(eth_b.index)
        m = u.notna() & (u > 0.5) & (u < 1.5); usdt[m] = u[m]; src[m] = "coinbase_usdt_usd"
    usdt_df = pd.DataFrame({"ts": eth_b.index, "usdt_usd": usdt.values, "source": src.values})
    usdt_df.to_csv(os.path.join(a.out, "usdt_usd_hourly.csv"), index=False)

    # per-asset hourly USD price
    btc = hourly_pairs[hourly_pairs.pair == "BTCUSDT"].set_index("ts")["close"]
    out = []
    coverage = []
    for asset, (pair, how, note) in BINANCE_MAP.items():
        if how == "one":
            s = pd.Series(1.0, index=eth_b.index); vol = pd.Series(np.nan, index=eth_b.index); qv = vol
        else:
            sub = hourly_pairs[hourly_pairs.pair == pair].set_index("ts")
            if sub.empty:
                coverage.append({"asset": asset, "pair": pair, "source": "binance", "first": None, "last": None, "note": "no data"}); continue
            s = sub["close"].reindex(eth_b.index); vol = sub["volume"].reindex(eth_b.index); qv = sub["quote_volume"].reindex(eth_b.index)
            if how == "inverse":                 # base is USDT, quote the asset: the asset volume is the quote volume
                s = 1.0 / s
                vol, qv = qv, vol
            elif how == "via_btc":               # quote is BTC: quote volume in USD through BTCUSDT
                s = s * btc.reindex(eth_b.index)
                qv = qv * btc.reindex(eth_b.index)
        df = pd.DataFrame({"ts": eth_b.index, "asset": asset, "pair": pair or "", "source": "binance", "close_quote": s.values,
                           "close_usd": (s * usdt).values, "volume_base": vol.values, "quote_volume": qv.values}).dropna(subset=["close_quote"])
        out.append(df)
        coverage.append({"asset": asset, "pair": pair, "source": "binance", "first": str(df.ts.min().date()), "last": str(df.ts.max().date()),
                         "hours": int(len(df)), "note": note})
    for asset, prod in COINBASE_ONLY.items():
        if prod in cb and len(cb[prod]):
            c = cb[prod].set_index("ts")["close"]
            df = pd.DataFrame({"ts": c.index, "asset": asset, "pair": prod, "source": "coinbase", "close_quote": c.values, "close_usd": c.values,
                               "volume_base": cb[prod].set_index("ts")["volume"].values, "quote_volume": np.nan})
            out.append(df)
            coverage.append({"asset": asset, "pair": prod, "source": "coinbase", "first": str(c.index.min().date()), "last": str(c.index.max().date()),
                             "hours": int(len(c)), "note": "Coinbase only"})
    for asset in ORACLE_ONLY:
        coverage.append({"asset": asset, "pair": "", "source": "oracle", "first": None, "last": None, "note": "not listed on Binance or Coinbase; the replay's on-chain oracle series stands in"})
    hourly = pd.concat(out, ignore_index=True)
    hourly.to_parquet(os.path.join(a.out, "hourly.parquet"), index=False)
    # daily
    h = hourly.copy(); h["date"] = h.ts.dt.floor("D")
    g = h.groupby(["asset", "date"])
    daily = g.agg(close_usd=("close_usd", "last"), open_usd=("close_usd", "first"), high_usd=("close_usd", "max"), low_usd=("close_usd", "min"),
                  usd_volume=("quote_volume", "sum"), hours=("close_usd", "size"), source=("source", "first")).reset_index()
    daily["date"] = daily["date"].dt.strftime("%Y-%m-%d")
    daily.to_csv(os.path.join(a.out, "daily.csv.gz"), index=False, compression="gzip")
    log(f"daily table: {len(daily)} asset-days")

    # cross-check Binance (in USD) against Coinbase USD books, hourly log difference. Only hours in which Coinbase
    # traded count: its candles repeat the last close through hours with no trade, and after a delisting (REN 2024)
    # that stale close is kept for months. The per-year table shows the thin first months after a listing.
    xchk, xchk_year = [], []
    for asset, (pair, how, _) in BINANCE_MAP.items():
        base = pair[:-4] if pair and pair.endswith("USDT") else None
        prod = f"{'1INCH' if asset == 'ONE_INCH' else base}-USD" if base else None
        if prod in cb and len(cb[prod]) and how == "direct":
            cc = cb[prod].set_index("ts")
            c = cc["close"][cc["volume"] > 0]
            b = hourly[hourly.asset == asset].set_index("ts")["close_usd"]
            j = pd.concat([b, c], axis=1, join="inner").dropna(); j.columns = ["b", "c"]
            if len(j) > 100:
                d = np.log(j.b / j.c)
                xchk.append({"asset": asset, "coinbase": prod, "hours": int(len(j)), "stale_hours_dropped": int((cc["volume"] <= 0).sum()),
                             "median_abs_log_diff_bp": float(1e4 * d.abs().median()), "p99_abs_log_diff_bp": float(1e4 * d.abs().quantile(0.99)),
                             "mean_log_diff_bp": float(1e4 * d.mean()), "share_over_100bp": float((d.abs() > 0.01).mean())})
                for yr, dy in d.groupby(d.index.year):
                    xchk_year.append({"asset": asset, "year": int(yr), "hours": int(len(dy)), "median_abs_log_diff_bp": float(1e4 * dy.abs().median()),
                                      "p99_abs_log_diff_bp": float(1e4 * dy.abs().quantile(0.99)), "mean_log_diff_bp": float(1e4 * dy.mean())})
    pd.DataFrame(xchk).to_csv(os.path.join(a.out, "crosscheck_coinbase.csv"), index=False)
    pd.DataFrame(xchk_year).to_csv(os.path.join(a.out, "crosscheck_coinbase_by_year.csv"), index=False)

    # depth from 1-minute klines
    if not a.no_minute and not (a.reuse_depth and os.path.exists(os.path.join(a.out, "depth_daily.csv.gz"))):
        log(f"binance 1m: {len(MINUTE_PAIRS)} pairs")
        st1 = download_binance(raw, MINUTE_PAIRS, "1m", a.start, a.end, a.workers)
        log(f"binance 1m done: {sum(v == 'ok' for v in st1.values())} files, {sum(v == 'missing' for v in st1.values())} missing")
        inv = {p: a_ for a_, (p, how, _) in BINANCE_MAP.items() if p and how == "direct"}
        inv.update(DEPTH_ASSET)
        drows = []
        for pair in MINUTE_PAIRS:
            d = os.path.join(raw, "binance", pair)
            for f in sorted(os.listdir(d)):
                if "-1m-" not in f:
                    continue
                df = read_klines(os.path.join(d, f))
                df["date"] = df.ts.dt.floor("D")
                for day, g in df.groupby("date"):
                    k = kyle_lambda(g)
                    if k:
                        k.update(asset=inv[pair], pair=pair, date=day.date().isoformat()); drows.append(k)
            log(f"depth {pair}: {sum(1 for r in drows if r['pair'] == pair)} days")
        depth = pd.DataFrame(drows)
        depth.to_csv(os.path.join(a.out, "depth_daily.csv.gz"), index=False, compression="gzip")

    # coverage report
    cov = pd.DataFrame(coverage)
    lines = ["# Exchange price coverage", "", f"Range requested {a.start} to {a.end}. Binance monthly kline dump; Coinbase public candles.", "",
             cov.to_markdown(index=False), "", "## Months missing on Binance (pair, month)", ""]
    lines += [f"- {p} {m}" for p, m in missing] or ["none"]
    lines += ["", "## Cross-check against Coinbase USD books (hourly, hours in which Coinbase traded)", "", pd.DataFrame(xchk).to_markdown(index=False) if xchk else "n/a",
              "", f"## Coinbase chunks that failed after five tries: {len(COINBASE_FAILED)}", ""] + [f"- {p} {s0} to {s1}" for p, s0, s1 in COINBASE_FAILED]
    with open(os.path.join(a.out, "coverage.md"), "w") as f:
        f.write("\n".join(lines))
    with open(os.path.join(a.out, "manifest.json"), "w") as f:
        json.dump({"start": a.start, "end": a.end, "pairs": pairs, "coinbase": COINBASE_PRODUCTS, "minute_pairs": MINUTE_PAIRS,
                   "binance_missing_months": missing, "run_utc": dt.datetime.utcnow().isoformat()}, f, indent=1)
    log("done")


if __name__ == "__main__":
    main()
