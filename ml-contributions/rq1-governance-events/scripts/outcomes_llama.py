"""G1 pilot: do clean Aave governance events move supply above noise?

Outcome data: DefiLlama's public protocol endpoint (https://api.llama.fi/protocol/aave-v2),
which needs no key. It gives, per day since 2020-11-29, the tokens of each asset
held by Aave v2 on Ethereum (`Ethereum`, supplied minus borrowed) and the tokens
borrowed (`Ethereum-borrowed`). Supplied = held + borrowed, in token units, so
price moves do not enter. The series covers the main and AMM markets together;
the AMM market listed only WETH, WBTC, stablecoins and LP tokens, so for the
other assets the series is the main market.

The fetch keeps a trimmed copy at raw/defillama/aave_v2_ethereum_daily.csv
(date, symbol, held, borrowed), so the analysis reruns offline.

For each clean proposal on Aave v2 main (out/risk_parameter_changes.csv), the
primary asset is the one with the largest liquidation-threshold move (LTV if
the proposal moved no threshold). The statistic at day c with window L is the
change in supply growth:

    g(c) = [log S(c + L) - log S(c)] - [log S(c) - log S(c - L)],

with c the first daily snapshot after the change. Placebo days are every day
within 365 days of the event whose two windows hold no other parameter change
to that asset on Aave v2 main, and that are at least 30 days after its listing.
Each event gets a robust z, (g - median) / (1.4826 MAD), and a two-sided rank
p-value against its placebos. Placebo windows overlap, so they measure noise
but are not independent draws.

A second statistic uses the post-change growth alone, log S(c + L) - log S(c),
because the change in growth also moves when supply falls before the change
(anticipation, as for ZRX in May 2024). Events within 30 days of the
2023-07-30 Curve exploit are flagged and the summary is repeated without
them: the event count's crisis list does not include that exploit, and CRV
positions on Aave v2 were unwound through September 2023.

Expected sign: a higher threshold or LTV makes the asset better collateral, so
supply growth should rise; a cut, and above all a cut to about zero that winds
the asset down, should lower it.

Aave v3 Core (--protocol aave_v3_core) uses https://api.llama.fi/protocol/aave-v3
the same way. Its Ethereum series sums every v3 market on Ethereum (Core, Prime,
EtherFi, Horizon), so an asset listed in more than one is mixed; events on assets
the event CSV also shows in Prime are flagged.

Run from scripts/:  SP="$(cd .. && pwd -W)" python outcomes_llama.py [--protocol aave_v3_core] [--refresh]
Writes out/outcome_check[_aave_v3].csv and out/outcome_check[_aave_v3].md.
"""
import argparse
import datetime as dt
import json
import os
import urllib.request

import numpy as np
import pandas as pd

SP = os.environ["SP"]
RAW = os.path.join(SP, "raw", "defillama")
PROTOCOLS = {  # event-CSV protocol -> (DefiLlama slug, trimmed file, output suffix, label)
    "aave_v2_main": ("aave-v2", "aave_v2_ethereum_daily.csv", "", "Aave v2"),
    "aave_v3_core": ("aave-v3", "aave_v3_ethereum_daily.csv", "_aave_v3", "Aave v3 Core"),
}
DAY = 86400
LENGTHS = (14, 30)
SPAN = 365
CURVE_EXPLOIT = "2023-07-30"   # Curve pool exploit; not in the event count's crisis list
# CSV symbol -> DefiLlama symbol, where they differ
ALIAS = {"xSUSHI": "XSUSHI", "ONE_INCH": "1INCH", "KNC": "KNCL"}


def fetch(slug, trim):
    url = f"https://api.llama.fi/protocol/{slug}"
    req = urllib.request.Request(url, headers={"User-Agent": "research-client"})
    with urllib.request.urlopen(req, timeout=180) as r:
        d = json.loads(r.read().decode("utf-8"))
    rows = {}
    for key, col in (("Ethereum", "held"), ("Ethereum-borrowed", "borrowed")):
        for snap in d["chainTvls"][key]["tokens"]:
            if snap["date"] % DAY:                         # the live, partial-day point
                continue
            day = dt.datetime.fromtimestamp(snap["date"], dt.timezone.utc).date().isoformat()
            for sym, amt in snap["tokens"].items():
                rows.setdefault((day, sym), {"date": day, "symbol": sym, "held": 0.0, "borrowed": 0.0})[col] = float(amt)
    os.makedirs(RAW, exist_ok=True)
    df = pd.DataFrame(rows.values()).sort_values(["symbol", "date"])
    df.to_csv(trim, index=False, float_format="%.6g")
    with open(trim.replace(".csv", ".FETCHED.txt"), "w") as fh:
        fh.write(f"{url} fetched {dt.datetime.now(dt.timezone.utc).isoformat(timespec='seconds')}; "
                 f"{df.date.min()} to {df.date.max()}, {df.symbol.nunique()} symbols\n")
    return df


def series(df, sym):
    name = ALIAS.get(sym, sym)
    if not (df.symbol == name).any():
        name = name.upper()
    s = df[df.symbol == name].copy()
    s["supplied"] = s.held + s.borrowed
    s = s.set_index(pd.to_datetime(s.date)).supplied.asfreq("D")
    return s


def post_growth(logS, c, L):
    if c < 0 or c + L >= len(logS) or not (np.isfinite(logS[c]) and np.isfinite(logS[c + L])):
        return np.nan
    return logS[c + L] - logS[c]


def binom_tail(k, n, p):
    """P(X >= k) for X ~ Binomial(n, p)."""
    from math import comb
    return float(sum(comb(n, j) * p ** j * (1 - p) ** (n - j) for j in range(k, n + 1)))


def compare(g, plac):
    p = np.asarray([x for x in plac if np.isfinite(x)])
    if not np.isfinite(g) or len(p) < 30:
        return np.nan, np.nan, len(p)
    med = np.median(p)
    mad = 1.4826 * np.median(np.abs(p - med))
    z = (g - med) / mad if mad > 0 else np.nan
    return z, (1 + np.sum(np.abs(p - med) >= abs(g - med))) / (1 + len(p)), len(p)


def growth_change(logS, c, L):
    if c - L < 0 or c + L >= len(logS):
        return np.nan
    a, b, e = logS[c - L], logS[c], logS[c + L]
    if not (np.isfinite(a) and np.isfinite(b) and np.isfinite(e)):
        return np.nan
    return (e - b) - (b - a)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--refresh", action="store_true", help="download DefiLlama again")
    ap.add_argument("--protocol", default="aave_v2_main", choices=sorted(PROTOCOLS))
    args = ap.parse_args()
    slug, trim_name, suffix, label = PROTOCOLS[args.protocol]
    trim = os.path.join(RAW, trim_name)
    df = fetch(slug, trim) if args.refresh or not os.path.exists(trim) else pd.read_csv(trim)

    ch = pd.read_csv(os.path.join(SP, "out", "risk_parameter_changes.csv"))
    v2 = ch[ch.protocol == args.protocol]
    in_prime = set(ch[ch.protocol == "aave_v3_prime"].symbol.str.upper()) if args.protocol == "aave_v3_core" else set()
    clean = v2[(v2.clean_candidate == 1) & (v2.large_collateral_change == 1)].copy()
    clean["absd"] = clean.delta_pp.abs()
    clean["is_lt"] = clean.param_class == "liquidation_threshold"
    prim = clean.sort_values(["is_lt", "absd"], ascending=False).groupby("tx").head(1)

    rows = []
    for _, ev in prim.sort_values("timestamp").iterrows():
        s = series(df, ev.symbol)
        if s.empty:
            rows.append({"date": ev.date, "symbol": ev.symbol, "note": "no DefiLlama series"})
            continue
        logS = np.log(np.where(s.to_numpy() > 0, s.to_numpy(), np.nan))
        days = s.index
        t_ev = pd.Timestamp(ev.timestamp, unit="s")
        c_ev = int(np.searchsorted(days, t_ev.normalize() + pd.Timedelta(days=1)))
        asset = v2[v2.market.str.lower() == ev.market.lower()]
        other = asset[asset.tx != ev.tx]
        other_idx = np.searchsorted(days, pd.to_datetime(other.timestamp, unit="s").dt.normalize() + pd.Timedelta(days=1))
        listed = asset[asset.is_initial == 1].timestamp.min()
        first_ok = np.searchsorted(days, pd.Timestamp(listed, unit="s") + pd.Timedelta(days=30)) if np.isfinite(listed) else 0
        lt = clean[(clean.tx == ev.tx) & (clean.market == ev.market) & clean.is_lt]
        move = (lt if len(lt) else clean[(clean.tx == ev.tx) & (clean.market == ev.market)]).iloc[0]
        sign = float(np.sign(move.delta_pp))
        winddown = bool(move.new_pct <= 1.0)
        row = {"date": ev.date, "symbol": ev.symbol, "proposal": str(ev.proposal_label), "param": move.param_class,
               "old_pct": move.old_pct, "new_pct": move.new_pct, "sign": sign, "winddown": winddown,
               "other_changes_within_30d": int(np.sum(np.abs(other_idx - c_ev) <= 30)), "note": ""}
        row["also_in_prime"] = ev.symbol.upper() in in_prime
        row["near_curve_exploit"] = bool(abs((pd.Timestamp(ev.date) - pd.Timestamp(CURVE_EXPLOIT)).days) <= 30)
        for L in LENGTHS:
            cs = [c for c in range(max(c_ev - SPAN, first_ok, L), min(c_ev + SPAN, len(logS) - L))
                  if abs(c - c_ev) >= 2 * L and not np.any((other_idx >= c - L) & (other_idx <= c + L))]
            for stat, fn in (("", growth_change), ("post", post_growth)):
                g = fn(logS, c_ev, L)
                z, pval, n_p = compare(g, [fn(logS, c, L) for c in cs])
                row.update({f"{stat}g{L}": g, f"{stat}z{L}": z, f"{stat}p{L}": pval, f"{stat}signed_z{L}": sign * z, f"n_placebo{L}": n_p})
        rows.append(row)
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(SP, "out", f"outcome_check{suffix}.csv"), index=False, float_format="%.5g")

    fp = trim.replace(".csv", ".FETCHED.txt")
    fetched = open(fp).read().strip() if os.path.exists(fp) else ""
    md = [f"# G1 pilot: supply response to clean {label} governance events", "",
          f"Generated by `scripts/outcomes_llama.py`. Data: {fetched}.", "",
          f"One asset per clean {label} proposal ({len(out)} proposals). The statistic is the change in log-supply "
          "growth across the change, against placebo days in the same asset's history (see the script's docstring). "
          "Supply is in token units, so price moves do not enter.", ""]
    for L in LENGTHS:
        md += [f"## Windows of {L} days", ""]
        for stat, lab in (("", "change in growth (post minus pre)"), ("post", "post-change growth only")):
            for excl, elab in ((False, "all events"), (True, f"without the {sum(out.near_curve_exploit.fillna(False))} events within 30 days of the Curve exploit")):
                d = out.dropna(subset=[f"{stat}p{L}"])
                if excl:
                    d = d[~d.near_curve_exploit.astype(bool)]
                n = len(d)
                k5, k10 = int((d[f"{stat}p{L}"] <= 0.05).sum()), int((d[f"{stat}p{L}"] <= 0.10).sum())
                md.append(f"- **{lab}, {elab}** ({n} events): rank p at or below 0.05 in {k5} (chance {0.05 * n:.1f}, "
                          f"binomial tail {binom_tail(k5, n, 0.05):.3f}); at or below 0.10 in {k10}; expected direction in "
                          f"{int((d[f'{stat}signed_z{L}'] > 0).sum())}.")
                for glab, m in (("raised", d.sign > 0), ("cut, not to zero", (d.sign < 0) & ~d.winddown.astype(bool)),
                                ("cut to 1% or less", d.winddown.astype(bool))):
                    dd = d[m]
                    if len(dd):
                        md.append(f"  - {glab}: {len(dd)} events, p at or below 0.10 in {int((dd[f'{stat}p{L}'] <= 0.10).sum())}, "
                                  f"expected direction in {int((dd[f'{stat}signed_z{L}'] > 0).sum())}.")
        md.append("")
    md += ["## Events", "", "z is robust, (g - median) / (1.4826 MAD), and is large when the placebo spread is tight; read the rank p. "
           "Curve marks events within 30 days of the 2023-07-30 Curve exploit.", "",
           "| Date | Asset | Proposal | Parameter | Old to new (%) | Other changes within 30 d | Curve | "
           "g, 14 d | z (p), 14 d | post, 14 d (p) | g, 30 d | z (p), 30 d | post, 30 d (p) |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for _, r in out.iterrows():
        if r.get("note"):
            md.append(f"| {r.date} | {r.symbol} | | | | | | {r.note} | | | | | |")
            continue
        cell = lambda L: f"{r[f'z{L}']:+.2f} ({r[f'p{L}']:.3f})" if np.isfinite(r[f"p{L}"]) else "n/a"  # noqa: E731
        md.append(f"| {r.date} | {r.symbol} | {'' if r.proposal == 'nan' else r.proposal.replace('Aave gov ', '').replace(' (mainnet PayloadsController)', '')} | "
                  f"{r.param} | {r.old_pct:g} to {r.new_pct:g} | {int(r.other_changes_within_30d)} | {'yes' if r.near_curve_exploit else ''} | "
                  f"{r.g14:+.3f} | {cell(14)} | {r.postg14:+.3f} ({r.postp14:.3f}) | {r.g30:+.3f} | {cell(30)} | {r.postg30:+.3f} ({r.postp30:.3f}) |")
    text = "\n".join(md) + "\n"
    if in_prime:
        mixed = sorted(set(out[out.also_in_prime.fillna(False).astype(bool) & (out.note.fillna('') == '')].symbol))
        text += "\nAssets also listed in Aave v3 Prime, whose DefiLlama series mixes both markets: " + (", ".join(mixed) or "none") + ".\n"
    with open(os.path.join(SP, "out", f"outcome_check{suffix}.md"), "w", encoding="utf-8") as fh:
        fh.write(text)
    print(text)


if __name__ == "__main__":
    main()
