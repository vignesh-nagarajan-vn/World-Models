"""Hourly ETH price, net flow and depth on the WETH pools against USDC, USDT and
DAI, from the D1 side extract: the on-chain leg of the DEX-to-exchange gap that
the arbitrageur closes (W2) and of the P2 regression (M3).

    python experiments/build_dex_hourly.py --side DIR [--out results/dex_panel]

Per UTC hour, aggregated over the WETH/stable pools (Uniswap v2 and v3):
  price_usd       volume-weighted average price of the hour's swaps, USD per ETH (stable = 1 USD)
  last_price_usd  the hour's last swap price on the deepest pool that traded
  eth_bought      WETH taken out of the pools by swappers in the hour (whole tokens): the direction an
                  arbitrageur trades when the pool price is below the exchange price
  eth_sold        WETH put into the pools by swappers
  net_eth_flow    eth_bought - eth_sold (positive: swappers bought ETH on the DEX)
  usd_volume      stablecoin volume of the hour's swaps
  swaps           number of swaps
  eth_depth       WETH reserve summed over the pools at the hour's end (v3: virtual active-range reserve),
                  carried forward through quiet hours
Hours with no swap in any pool are absent. Writes dex_hourly_eth.csv.gz. Descriptive data; no claim.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import gzip
import os
import sys
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

from wmcredit.data import aws_logs, d1_spec  # noqa: E402
from wmcredit.data.abi import topic0  # noqa: E402

BLOCK, TS, TXI, LI, TX, ADDR, T0, T1, T2, T3, DATA = range(11)
SYNC = topic0("Sync(uint112,uint112)")
V2_SWAP = topic0("Swap(address,uint256,uint256,uint256,uint256,address)")
V3_SWAP = topic0("Swap(address,address,int256,int256,uint160,uint128,int24)")
Q96 = 2 ** 96
STABLES = {"USDC", "USDT", "DAI"}


def _word(data: str, k: int) -> int:
    return int(data[2 + 64 * k: 66 + 64 * k], 16)


def _signed(v: int) -> int:
    return v - (1 << 256) if v >= 1 << 255 else v


def build(side_dir: str, require_contiguous: bool = True):
    spec = d1_spec.build()
    pools_all = d1_spec.dex_pools(spec)
    pools = {a: p for a, p in pools_all.items() if {p["symbol0"], p["symbol1"]} & STABLES and "WETH" in (p["symbol0"], p["symbol1"])}
    dec = {r.underlying.lower(): r.decimals for r in spec.aave_reserves}
    for c in spec.ctokens.values():
        if c["underlying"] and c["decimals"]:
            dec.setdefault(c["underlying"].lower(), int(c["decimals"]))
    reserves = {}                                      # pool -> WETH reserve (whole tokens)
    hours = defaultdict(lambda: {"bought": 0.0, "sold": 0.0, "usd": 0.0, "swaps": 0, "pv": 0.0, "last": {}})
    for row in aws_logs.iter_rows(side_dir, addresses=set(pools), require_contiguous=require_contiguous):
        p = pools[row[ADDR]]
        eth_is_0 = p["symbol0"] == "WETH"
        d0, d1 = 10.0 ** dec.get(p["token0"], 18), 10.0 ** dec.get(p["token1"], 18)
        de, ds = (d0, d1) if eth_is_0 else (d1, d0)
        hour = dt.datetime.fromtimestamp(int(row[TS]), dt.timezone.utc).strftime("%Y-%m-%dT%H")
        t0, data = row[T0], row[DATA]
        if t0 == SYNC and p["dex"] == "uniswap_v2":
            r0, r1 = _word(data, 0) / d0, _word(data, 1) / d1
            reserves[row[ADDR]] = r0 if eth_is_0 else r1
        elif t0 == V2_SWAP and p["dex"] == "uniswap_v2":
            in0, in1, out0, out1 = (_word(data, k) for k in range(4))
            eth_in, eth_out = (in0 / d0, out0 / d0) if eth_is_0 else (in1 / d1, out1 / d1)
            st_in, st_out = (in1 / d1, out1 / d1) if eth_is_0 else (in0 / d0, out0 / d0)
        elif t0 == V3_SWAP and p["dex"] == "uniswap_v3":
            a0, a1 = _signed(_word(data, 0)) / d0, _signed(_word(data, 1)) / d1   # positive = into the pool
            sqrtp, liq = _word(data, 2) / Q96, _word(data, 3)
            if sqrtp > 0:
                r0 = liq / sqrtp / d0
                r1 = liq * sqrtp / d1
                reserves[row[ADDR]] = r0 if eth_is_0 else r1
            ae, as_ = (a0, a1) if eth_is_0 else (a1, a0)
            eth_in, eth_out = max(ae, 0.0), max(-ae, 0.0)
            st_in, st_out = max(as_, 0.0), max(-as_, 0.0)
        else:
            continue
        if t0 == SYNC:
            continue
        h = hours[hour]
        eth = eth_in + eth_out; usd = st_in + st_out
        if eth > 0 and usd > 0:
            h["swaps"] += 1
            h["bought"] += eth_out; h["sold"] += eth_in; h["usd"] += usd
            h["pv"] += usd                                   # sum of USD, divided by sum of ETH gives the VWAP
            h["last"][row[ADDR]] = (usd / eth, reserves.get(row[ADDR], 0.0))
            h["eth"] = h.get("eth", 0.0) + eth
            h["depth"] = sum(reserves.values())
    return hours


def write(out: str, hours) -> int:
    os.makedirs(out, exist_ok=True)
    n = 0
    with gzip.open(os.path.join(out, "dex_hourly_eth.csv.gz"), "wt", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["hour", "price_usd", "last_price_usd", "eth_bought", "eth_sold", "net_eth_flow", "usd_volume", "swaps", "eth_depth"])
        for hour in sorted(hours):
            h = hours[hour]
            if not h["swaps"]:
                continue
            vwap = h["pv"] / h["eth"]
            last = max(h["last"].values(), key=lambda t: t[1])[0] if h["last"] else vwap
            w.writerow([hour, f"{vwap:.6g}", f"{last:.6g}", f"{h['bought']:.6g}", f"{h['sold']:.6g}", f"{h['bought'] - h['sold']:.6g}",
                        f"{h['usd']:.6g}", h["swaps"], f"{h.get('depth', 0.0):.6g}"])
            n += 1
    return n


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--side", required=True)
    ap.add_argument("--out", default=os.path.join(HERE, "results", "dex_panel"))
    ap.add_argument("--allow-gaps", action="store_true")
    a = ap.parse_args(argv)
    hours = build(a.side, require_contiguous=not a.allow_gaps)
    n = write(a.out, hours)
    print(f"{n} hours with WETH/stable swaps; wrote {a.out}/dex_hourly_eth.csv.gz")
    return 0


if __name__ == "__main__":
    sys.exit(main())
