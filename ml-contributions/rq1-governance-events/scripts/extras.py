import analyze, datetime as dt
from collections import Counter
rows=[r for r in analyze.out if not r["is_initial"] and r["param_class"] not in("other","listing") and r["scope"]!="emode_category"]
print("== per crisis windows (+-30d): rows by class, protocols; first change at/after crisis date")
for nm,c in analyze.CRISES:
    w=[r for r in rows if abs((dt.date.fromisoformat(r["date"])-c).days)<=30]
    aft=sorted([r for r in rows if dt.date.fromisoformat(r["date"])>=c],key=lambda r:r["timestamp"])
    pre=[r for r in w if dt.date.fromisoformat(r["date"])<c]; post=[r for r in w if dt.date.fromisoformat(r["date"])>=c]
    print(nm,c,"window rows",len(w),"pre",len(pre),"post",len(post),dict(Counter(r["protocol"] for r in w)),dict(Counter(r["param_class"] for r in w)))
    print("   unique tx in window:",len({r['tx'] for r in w}),"; first change after crisis:",aft[0]["date"],aft[0]["protocol"],aft[0]["symbol"],aft[0]["parameter"],"| days:",(dt.date.fromisoformat(aft[0]["date"])-c).days)
    L=[r for r in w if r["large_collateral_change"]]
    for r in L[:6]: print("     large:",r["date"],r["protocol"],r["symbol"],r["parameter"],r["old_pct"],"->",r["new_pct"],r["proposal_label"])
print("== unique txs by year & protocol (core)")
t=Counter((r["year"],r["protocol"]) for r in {(r["tx"],r["protocol"],r["year"]):r for r in rows}.values()); 
for k,v in sorted(t.items()): print(k,v)
print("== asset-interventions per protocol for large", Counter(p for p,_,_ in {(r['protocol'],r['market'],r['tx']) for r in rows if r['large_collateral_change']}))
ac=Counter(r["symbol"] for r in rows if r["large_collateral_change"]); print("top assets large",ac.most_common(12), "distinct assets",len(ac))
print("distinct (protocol,asset) with any large:",len({(r['protocol'],r['market']) for r in rows if r['large_collateral_change']}))
# lead-time between consecutive large changes on same asset
