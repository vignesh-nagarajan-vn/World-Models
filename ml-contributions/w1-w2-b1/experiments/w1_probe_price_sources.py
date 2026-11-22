"""Identify the Aave v2 price sources that log nothing, from exact liquidation amounts.

Most price sources of the main market are Chainlink feed proxies, and the logs
tie each one to its aggregators (`AddedAccess`). A few sources are adapter
contracts: they combine feeds with a formula and emit no event, so no log says
what they compute. A liquidation does: `liquidatedCollateralAmount` is an
integer function of the two oracle prices, so with one price known the other
is pinned to a narrow interval, and a candidate formula either reproduces the
amount to the wei or it does not.

This script replays the market with every adapter switched off, and for each
liquidation that then lacks exactly one of its two prices it tries a fixed
family of formulas over all Chainlink answers known at that block:

  direct          the aggregator's answer
  eth_fixed       1e18                                       one ETH
  usd             answer x 1e18 // (ETH/USD answer)          a USD feed converted to ETH
  usd_fixed:c     c x 1e18 // (ETH/USD answer)               a constant c of US dollars (8 decimals) converted to ETH,
                                                             for c a whole tenth of a cent, tried when the
                                                             amounts pin the price more finely than that
  via_usd         (answer x ETH/USD // 1e18) x 1e18 // ETH/USD   an ETH feed taken to USD with 8 decimals and back
  bar             answer x SUSHI held by the SushiBar // xSUSHI supply
  product         answer_a x answer_b // 1e8 or // 1e18      two feeds chained
  ratio           answer_a x 1e18 // answer_b                any feed over any other
A formula that is right reproduces every liquidation of its source. One that
fits by chance (a round dollar constant inside the rounding window of a small
seizure, say) collects a few.

It reports, per source address, how many liquidations each formula reproduces
out of those it was tried on: all of the source's liquidations for a fixed
price, those between its first and last success for a feed formula (feeds
come and go), those whose amounts pin a dollar constant for `usd_fixed`. A
formula enters `aave_chain.MAINNET_PRICE_ADAPTERS` only when it fails on none.
The output is the evidence behind that table.

    python experiments/w1_probe_price_sources.py --logs <extract folder> [--start 2019-05-07] [--end 2024-12-31]

Nothing here is a claim about the contracts' source code, which this
repository has not read. The claim is narrower: these formulas reproduce
every checked amount.
"""
from __future__ import annotations

import argparse
import bisect
import json
import os
import sys
import time
from collections import Counter, defaultdict
from typing import Dict, List, Optional, Tuple

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

from wmcredit.data import aws_logs, d1_spec  # noqa: E402
from wmcredit.protocol import aave_chain as C  # noqa: E402


USD_STEP = 10**5            # a tenth of a cent, in the 8 decimals of a USD feed
FAMILIES = ("eth_fixed", "usd_fixed", "direct", "usd", "via_usd", "bar", "product8", "product18", "ratio", "(none)")


def _family_rank(formula: str) -> int:
    head = formula.split(":")[0]
    return FAMILIES.index(head) if head in FAMILIES else len(FAMILIES)


class SourceProbe(C.AaveChainState):
    """An `AaveChainState` that, on a liquidation with one unpriced asset,
    votes for the formulas that reproduce its amounts."""

    def __init__(self, *args, pair_families: bool = True, **kwargs):
        super().__init__(*args, **kwargs)
        self.votes: Dict[str, Counter] = defaultdict(Counter)       # source -> formula -> liquidations reproduced
        self.probed: Counter = Counter()                            # source -> liquidations probed
        self.span: Dict[Tuple[str, str], List[int]] = {}            # (source, formula) -> first and last block reproduced
        self.blocks: Dict[str, List[int]] = defaultdict(list)       # source -> blocks probed
        self.asset_of: Dict[str, str] = {}
        self.fixed_applicable: Counter = Counter()                  # source -> liquidations whose amounts pin a dollar constant
        self._pinned = False
        self.pair_families = pair_families

    # ---- the formula family ---------------------------------------------------------------
    def _hypotheses(self, target: float, tol: float, pairs: bool = False) -> List[Tuple[str, int]]:
        """Formula values within `tol` (relative) of the implied price: the
        one-feed formulas, or with `pairs` the two-feed ones."""
        o = self.oracle
        out: List[Tuple[str, int]] = []
        lo, hi = target * (1 - tol), target * (1 + tol)
        usd = o.sources.get(C.USD_KEY)
        eth = o.feed(usd) if usd else []
        live = [(a, agg) for agg, (a, _) in o.answers.items() if a > 0]
        if not pairs:
            if lo <= 10**18 <= hi:
                out.append(("eth_fixed", 10**18))
            for e, _ in eth:
                # the dollar constant this liquidation implies, kept only if it is a whole tenth of a cent: any
                # price is some constant over ETH/USD, so an unrestricted constant would fit everything
                c = round(target * e / 10**18 / USD_STEP) * USD_STEP
                v = c * 10**18 // e if c > 0 else 0
                if tol * c < USD_STEP / 2:                        # the amounts must pin the constant more finely than the step
                    self._pinned = True
                    if lo <= v <= hi:
                        out.append((f"usd_fixed:{c}", v))
            for a, agg in live:
                if lo <= a <= hi:
                    out.append((f"direct:{agg}", a))
                for e, _ in eth:
                    v = a * 10**18 // e
                    if lo <= v <= hi:
                        out.append((f"usd:{agg}", v))
                    v = (a * e // 10**18) * 10**18 // e
                    if lo <= v <= hi:
                        out.append((f"via_usd:{agg}", v))
                if o.bar_supply > 0:
                    v = a * o.bar_sushi // o.bar_supply
                    if lo <= v <= hi:
                        out.append((f"bar:{agg}", v))
            return out
        # two-feed formulas: a x b // 10^k and a x 1e18 // b
        vals = sorted(live)
        keys = [v for v, _ in vals]
        for a, agg in live:
            for k in (8, 18):
                b_lo, b_hi = lo * 10**k / a, hi * 10**k / a
                for b, agg_b in vals[bisect.bisect_left(keys, b_lo): bisect.bisect_right(keys, b_hi)]:
                    if agg < agg_b:
                        out.append((f"product{k}:{agg}*{agg_b}", a * b // 10**k))
            b_lo, b_hi = a * 10**18 / hi, a * 10**18 / lo
            for b, agg_b in vals[bisect.bisect_left(keys, b_lo): bisect.bisect_right(keys, b_hi)]:
                if agg != agg_b:
                    out.append((f"ratio:{agg}/{agg_b}", a * 10**18 // b))
        return out

    def check_liquidation(self, row) -> C.LiquidationRecord:
        rec = super().check_liquidation(row)
        if rec.status != "no_price":
            return rec
        coll, debt, user = C._a(row[C.T1]), C._a(row[C.T2]), C._a(row[C.T3])
        known_c, known_d = self.oracle.candidates(coll), self.oracle.candidates(debt)
        if bool(known_c) == bool(known_d):
            return rec                                   # both priced (a third asset is missing) or neither
        unknown = debt if known_c else coll
        src = self.oracle.sources.get(unknown)
        if not src:
            return rec
        p = self.pool
        cr, dr = p.reserves[coll], p.reserves[debt]
        bonus = cr.config.liquidation_bonus_bps
        cover, seized = rec.debt_to_cover, rec.collateral_amount
        if not (cover and seized and bonus):
            return rec
        self.probed[src] += 1
        self.blocks[src].append(rec.block)
        self.asset_of[src] = self.symbol[unknown]
        # prices the user's other assets need; the amounts depend on the two liquidated assets only
        for a in p.reserves:
            if a not in p.prices:
                p.prices[a] = 1
        hits = set()
        self._pinned = False
        tol = max(4.0 / seized, 4.0 / cover, 1e-9)
        for pairs in ((False, True) if self.pair_families else (False,)):
            for kp, _ in (known_c or known_d):
                # seized = percent_mul(pd x cover x 10^cdec, bonus) // (pc x 10^ddec), solved for the missing price
                num = seized * 10**dr.config.decimals * 10**4
                den = cover * 10**cr.config.decimals * bonus
                target = kp * num / den if unknown == debt else kp * den / num
                for name, value in self._hypotheses(target, tol, pairs):
                    if name in hits or value <= 0:
                        continue
                    p.prices[coll], p.prices[debt] = (kp, value) if unknown == debt else (value, kp)
                    if self._preview(coll, debt, user, cover, seized)["amount_match"]:
                        hits.add(name)
        self.fixed_applicable[src] += self._pinned
        for name in hits:
            self.votes[src][name] += 1
            sp = self.span.setdefault((src, name), [rec.block, rec.block])
            sp[1] = rec.block
        if not hits:
            self.votes[src]["(none)"] += 1
        return rec

    def table(self, top: int = 8) -> List[dict]:
        """Per source: the formulas by liquidations reproduced, and for each
        aggregator in a formula the readers it granted access to, one of
        which is the feed proxy the source reads."""
        granted: Dict[str, List[str]] = defaultdict(list)
        for reader, aggs in self.oracle.readers.items():
            for a in aggs:
                granted[a].append(reader)
        out = []
        for src, n in self.probed.most_common():
            rows = []
            for name, k in self.votes[src].items():
                sp = self.span.get((src, name))
                # the liquidations the formula had a chance on: all of them for a constant the amounts pin, else
                # those between the first and the last one it reproduced (a feed is not live for ever)
                if name.startswith("usd_fixed"):
                    tried = self.fixed_applicable[src]
                elif name == "eth_fixed" or name == "(none)":
                    tried = n
                else:
                    tried = sum(1 for b in self.blocks[src] if sp and sp[0] <= b <= sp[1])
                aggs = [x for x in name.replace("*", ":").replace("/", ":").split(":")[1:] if x.startswith("0x")]
                rows.append({"formula": name, "reproduced": k, "tried": tried, "failed": max(tried - k, 0), "first_block": sp[0] if sp else None,
                             "last_block": sp[1] if sp else None, "readers": {a: sorted(granted.get(a, [])) for a in aggs}})
            # most reproduced first, a failure counting as twenty against; among equals the simpler family
            # (a USD feed is also a ratio of two feeds)
            rows.sort(key=lambda r: (-(r["reproduced"] - 20 * r["failed"]) if r["formula"] != "(none)" else 1, _family_rank(r["formula"]), r["formula"]))
            out.append({"source": src, "asset": self.asset_of.get(src), "probed": n, "formulas": rows[:top]})
        return out


def run(logs: str, start: str, end: str, adapters: Optional[dict] = None, pair_families: bool = True, rq1_dir: Optional[str] = None) -> SourceProbe:
    spec = d1_spec.build(rq1_dir) if rq1_dir else d1_spec.build()
    core = spec.aave_core
    sym = {r.symbol: r for r in spec.aave_reserves}
    state = SourceProbe(spec.aave_reserves, core["POOL"], core["POOL_CONFIGURATOR"], core["ORACLE"], steth=sym["stETH"].underlying,
                        unsupported=[sym["AMPL"].underlying], pair_families=pair_families)
    state.oracle.adapters = {k.lower(): v for k, v in (adapters or {}).items()}
    addrs = set(core.values()) | set(state.token) | {C.SUSHI, C.SUSHI_BAR}
    rows = aws_logs.iter_rows(logs, start, end, addresses=addrs, topic0=C.ORACLE_TOPICS)
    C.replay(rows, state)
    return state


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--logs", required=True, help="folder written by d1-data-pipeline/scripts/aws_extract.py")
    ap.add_argument("--start", default=d1_spec.COMPOUND_GENESIS_DATE, help="first day; start early enough to see every feed's access grants")
    ap.add_argument("--end", default=None)
    ap.add_argument("--keep-known", action="store_true", help="keep the adapters already in MAINNET_PRICE_ADAPTERS and probe only what is left")
    ap.add_argument("--out", default=os.path.join(HERE, "results", "w1_real", "price_source_probe.json"))
    a = ap.parse_args(argv)
    t = time.time()
    state = run(a.logs, a.start, a.end, adapters=C.MAINNET_PRICE_ADAPTERS if a.keep_known else None)
    table = state.table()
    for entry in table:
        print(f"{entry['asset']} source {entry['source']}: {entry['probed']} liquidations probed")
        for f in entry["formulas"]:
            print(f"    {f['formula']:75s} {f['reproduced']:6d} of {f['tried']} tried, blocks {f['first_block']} to {f['last_block']}")
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump({"start": a.start, "end": a.end, "kept_known_adapters": bool(a.keep_known), "seconds": round(time.time() - t, 1),
                   "sources": table}, f, indent=1)
    print("wrote", a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
