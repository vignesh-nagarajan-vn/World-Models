"""Daily DEX pool panel from the D1 side extract: the liquidity that liquidated
collateral is sold into, for the price-impact inputs of M1 and M3 (L_phi, K).

    python experiments/build_dex_panel.py --side DIR [--out results/dex_panel]

Pools are the candidates of `d1_spec.dex_pools`: Uniswap v2 pairs and Uniswap
v3 pools of every Aave v2 and Compound v2 underlying against WETH, USDC, USDT
and DAI. Candidates that never existed emit nothing and are absent here.

Per pool and UTC day, from the day's last state-changing log:
  reserve0, reserve1   Uniswap v2: the pair's reserves from `Sync`.
                       Uniswap v3: virtual reserves of the active range,
                       L / sqrtP and L * sqrtP, from `Swap` (sqrtPriceX96, liquidity).
                       They give the local depth a small trade meets; a large
                       trade leaves the range and meets other liquidity.
  price                token1 per token0 in whole tokens, decimals applied
  swaps, volume0, volume1   the day's number of swaps and the absolute token
                       amounts swapped, in whole tokens
Days without a swap carry the last state forward and have swaps = 0. A v3 pool
whose only logs are Mint or Burn has no state until its first swap.

Writes dex_daily.csv.gz and dex_pools.json (pool metadata). Descriptive data;
no claim.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import gzip
import json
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


def _word(data: str, k: int) -> int:
    return int(data[2 + 64 * k: 66 + 64 * k], 16)


def _signed(v: int) -> int:
    return v - (1 << 256) if v >= 1 << 255 else v


def build(side_dir: str, require_contiguous: bool = True):
    spec = d1_spec.build()
    pools = d1_spec.dex_pools(spec)
    dec = {r.underlying.lower(): r.decimals for r in spec.aave_reserves}
    for c in spec.ctokens.values():
        if c["underlying"] and c["decimals"]:
            dec.setdefault(c["underlying"].lower(), int(c["decimals"]))
    state = {}                                      # pool -> (reserve0, reserve1) in whole tokens
    day_stats = defaultdict(lambda: [0, 0.0, 0.0])  # (pool, day) -> swaps, volume0, volume1
    snaps = {}                                      # (pool, day) -> reserves at the day's last state log
    seen_days = []
    for row in aws_logs.iter_rows(side_dir, addresses=set(pools), require_contiguous=require_contiguous):
        p = pools[row[ADDR]]
        d0, d1 = 10.0 ** dec.get(p["token0"], 18), 10.0 ** dec.get(p["token1"], 18)
        day = dt.datetime.fromtimestamp(int(row[TS]), dt.timezone.utc).strftime("%Y-%m-%d")
        if not seen_days or seen_days[-1] != day:
            seen_days.append(day)
        t0, data = row[T0], row[DATA]
        if t0 == SYNC and p["dex"] == "uniswap_v2":
            state[row[ADDR]] = (_word(data, 0) / d0, _word(data, 1) / d1)
            snaps[(row[ADDR], day)] = state[row[ADDR]]
        elif t0 == V2_SWAP and p["dex"] == "uniswap_v2":
            s = day_stats[(row[ADDR], day)]
            s[0] += 1
            s[1] += (_word(data, 0) + _word(data, 2)) / d0
            s[2] += (_word(data, 1) + _word(data, 3)) / d1
        elif t0 == V3_SWAP and p["dex"] == "uniswap_v3":
            a0, a1 = _signed(_word(data, 0)), _signed(_word(data, 1))
            sqrtp, liq = _word(data, 2) / Q96, _word(data, 3)
            if sqrtp > 0:
                state[row[ADDR]] = (liq / sqrtp / d0, liq * sqrtp / d1)
                snaps[(row[ADDR], day)] = state[row[ADDR]]
            s = day_stats[(row[ADDR], day)]
            s[0] += 1
            s[1] += abs(a0) / d0
            s[2] += abs(a1) / d1
    return pools, snaps, day_stats, seen_days


def write(out: str, pools, snaps, day_stats, seen_days) -> int:
    os.makedirs(out, exist_ok=True)
    active = sorted({p for p, _ in snaps})
    if not seen_days:
        return 0
    first, last = dt.date.fromisoformat(seen_days[0]), dt.date.fromisoformat(seen_days[-1])
    days = [(first + dt.timedelta(days=i)).isoformat() for i in range((last - first).days + 1)]
    n = 0
    with gzip.open(os.path.join(out, "dex_daily.csv.gz"), "wt", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["date", "pool", "dex", "fee", "symbol0", "symbol1", "reserve0", "reserve1", "price", "swaps", "volume0", "volume1"])
        for pool in active:
            meta = pools[pool]
            cur = None
            for day in days:
                cur = snaps.get((pool, day), cur)
                if cur is None:
                    continue
                s = day_stats.get((pool, day), (0, 0.0, 0.0))
                price = cur[1] / cur[0] if cur[0] > 0 else float("nan")
                w.writerow([day, pool, meta["dex"], meta["fee"], meta["symbol0"], meta["symbol1"], f"{cur[0]:.8g}", f"{cur[1]:.8g}",
                            f"{price:.8g}", s[0], f"{s[1]:.8g}", f"{s[2]:.8g}"])
                n += 1
    with open(os.path.join(out, "dex_pools.json"), "w") as fh:
        json.dump({p: pools[p] for p in active}, fh, indent=1)
        fh.write("\n")
    return n


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--side", required=True)
    ap.add_argument("--out", default=os.path.join(HERE, "results", "dex_panel"))
    ap.add_argument("--allow-gaps", action="store_true")
    a = ap.parse_args(argv)
    pools, snaps, stats, days = build(a.side, require_contiguous=not a.allow_gaps)
    n = write(a.out, pools, snaps, stats, days)
    print(f"{len({p for p, _ in snaps})} pools with state, {n} pool-days, {days[0] if days else '-'} to {days[-1] if days else '-'}")
    print("wrote", a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
