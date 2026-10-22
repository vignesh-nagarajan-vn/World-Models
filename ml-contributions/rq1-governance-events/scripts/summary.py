import os,sys,json
from collections import Counter, defaultdict
import analyze
rows=[r for r in analyze.out]
ch=[r for r in rows if not r["is_initial"] and r["param_class"]!="listing"]
em=[r for r in ch if r["scope"]=="emode_category"]
core=[r for r in ch if r["param_class"]!="other" and r["scope"]!="emode_category"]
def table(counter, rk, ck, title):
    rks=sorted({k[0] for k in counter}); cks=sorted({k[1] for k in counter})
    print(f"\n**{title}**\n"); print("| "+rk+" | "+" | ".join(map(str,cks))+" | total |"); print("|"+"---|"*(len(cks)+2))
    for a in rks:
        v=[counter.get((a,b),0) for b in cks]; print(f"| {a} | "+" | ".join(map(str,v))+f" | {sum(v)} |")
    tot=[sum(counter.get((a,b),0) for a in rks) for b in cks]; print("| **total** | "+" | ".join(map(str,tot))+f" | {sum(tot)} |")
print("EMODE category rows (excluded from headline):",len(em),"| large:",sum(r["large_collateral_change"] for r in em),dict(Counter(r["param_class"] for r in em)))
print("rows since 2020 (all):",len(rows),"| non-initial changes (requested classes):",len(core),"| initial/listing:",len(rows)-len(ch))
table(Counter((r["protocol"],r["param_class"]) for r in core),"protocol","param class","Changes by protocol x parameter class")
table(Counter((r["year"],r["protocol"]) for r in core),"year","protocol","Changes by year x protocol")
table(Counter((r["year"],r["param_class"]) for r in core),"year","param class","Changes by year x parameter class")
tx=Counter(); 
print("\nUnique (protocol,tx):",len({(r['protocol'],r['tx']) for r in core}),"| unique tx:",len({r['tx'] for r in core}))
print("Unique (protocol,asset,tx) asset-interventions:",len({(r['protocol'],r['market'],r['tx']) for r in core}))
print("By protocol unique tx:",dict(Counter(p for p,_ in {(r['protocol'],r['tx']) for r in core})))
print("Governance-vote-linked rows:",sum(r["governance_vote_exec"] for r in core),"of",len(core), "| unique linked tx:",len({r['tx'] for r in core if r['governance_vote_exec']}))
print("By protocol linked share:",{p:f"{sum(r['governance_vote_exec'] for r in core if r['protocol']==p)}/{sum(1 for r in core if r['protocol']==p)}" for p in sorted({r['protocol'] for r in core})})
L=[r for r in core if r["large_collateral_change"]]
print("\nLARGE (ltv/lt, |d|>=2pp, old>0, non-initial):",len(L),"rows;",len({(r['protocol'],r['market'],r['tx']) for r in L}),"asset-interventions;",len({r['tx'] for r in L}),"tx")
for thr in (1,2,5,10):
    print(f"  |d|>={thr}pp (ltv/lt, old>0):",sum(1 for r in core if r['param_class'] in('ltv','liquidation_threshold') and r['delta_pp'] is not None and r['old_pct'] and r['old_pct']>0 and abs(r['delta_pp'])>=thr))
table(Counter((r["protocol"],r["param_class"]) for r in L),"protocol","class","Large changes")
table(Counter((r["year"],r["protocol"]) for r in L),"year","protocol","Large changes by year")
print("\nLarge direction: decreases",sum(1 for r in L if r['delta_pp']<0),"increases",sum(1 for r in L if r['delta_pp']>0))
print("\nCRISIS (within 30d, either side), all core changes / large changes / large asset-interventions:")
for nm,_ in analyze.CRISES:
    a=[r for r in core if r["crisis_nearest"]==nm and r["within30_any"]]; b=[r for r in a if r["large_collateral_change"]]
    af=[r for r in b if r["days_to_nearest_crisis"]>=0]
    print(f"  {nm}: all={len(a)} large={len(b)} (after-only large={len(af)}) large asset-interventions={len({(r['protocol'],r['market'],r['tx']) for r in b})} protocols={dict(Counter(r['protocol'] for r in a))}")
print("  any crisis: all",sum(r['within30_any'] for r in core),"large",sum(r['within30_any'] for r in L),"; after-only all",sum(r['within30_after_only'] for r in core),"large",sum(r['within30_after_only'] for r in L))
C=[r for r in core if r["clean_candidate"]]
print("\nCLEAN candidates (large ltv/lt, outside crisis+-30d, no other tx on same asset +-7d):",len(C),"rows;",len({(r['protocol'],r['market'],r['tx']) for r in C}),"asset-interventions;",len({r['tx'] for r in C}),"tx")
print(" by protocol:",dict(Counter(r['protocol'] for r in C)),"by year:",dict(sorted(Counter(r['year'] for r in C).items())))
print(" governance-linked clean:",sum(r['governance_vote_exec'] for r in C))
# batch size
bs=Counter(); 
for k,v in Counter((r['protocol'],r['tx']) for r in core).items(): bs[k]=v
print("\nMedian rows per tx:",sorted(bs.values())[len(bs)//2],"max",max(bs.values()))
print("Date range:",min(r['date'] for r in core),max(r['date'] for r in core))
