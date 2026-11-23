import json, os, re, csv, datetime as dt
from collections import Counter, defaultdict
import decode
from decode import rows, load, words, ts, key
from lib import RAW
EXT=os.path.join(os.environ["SP"],"ext"); OUT=os.path.join(os.environ["SP"],"out"); os.makedirs(OUT,exist_ok=True)

# ---------- symbols ----------
sym={}
for f in os.listdir(EXT):
    if f.endswith(".sol"):
        for m in re.finditer(r"(\w+)_UNDERLYING\s*=\s*(0x[0-9a-fA-F]{40})",open(os.path.join(EXT,f)).read()): sym[m.group(2).lower()]=m.group(1)
cj=json.load(open(os.path.join(EXT,"mainnet.json")))
for k,v in cj["Contracts"].items():
    if re.fullmatch(r"c[A-Z0-9]+",k) or k in ("cETH",): sym[v.lower()]=k
    elif re.fullmatch(r"[A-Z0-9]+",k): sym.setdefault(v.lower(),k)
for k,v in cj.get("cTokens",{}).items(): sym[v["address"].lower()]=v["symbol"]
extra=os.path.join(os.environ["SP"],"ext","symbols_extra.json")
if os.path.exists(extra): sym.update({k.lower():v for k,v in json.load(open(extra)).items()})
COMETS={"0xc3d688b66703497daa19211eedff47f25384cdc3":"cUSDCv3","0xa17581a9e3356d9a858b789d68b4d866e593ae94":"cWETHv3","0x3afdc9bca9213a35503b077a6072f3d0d5ab0840":"cUSDTv3","0x5d409e56d886231adaf00c8775665ad0f9897b56":"cUSDSv3","0x3d0bb1ccab520a66e607822fc55bc921738fafe3":"cwstETHv3"}
sym.update(COMETS)
def symof(m):
    if "/" in m: a,b=m.split("/"); return f"{sym.get(a.lower(),a[:10])}/{sym.get(b.lower(),b[:10])}"
    return sym.get(m.lower(),m if m=="comptroller" else m[:10])

# ---------- governance join ----------
gov={}
for n,kind in [("gov_aave_v2_exec","aave_gov_v2"),("gov_comp_bravo_exec","compound_bravo"),("gov_comp_alpha_exec","compound_alpha"),("gov_aave_v3_payload_exec","aave_v3_payload")]:
    for l in load(n): gov.setdefault(l["transactionHash"].lower(),[]).append((kind,int(l["data"][:66],16)))
def link(tx):
    g=gov.get(tx.lower()); 
    if not g: return "",""
    kind,i=g[0]
    if kind=="aave_gov_v2": return f"https://app.aave.com/governance/proposal/?proposalId={i}",f"Aave gov v2 on-chain proposal id {i}"
    if kind in ("compound_bravo","compound_alpha"): return f"https://compound.finance/governance/proposals/{i}",f"Compound proposal #{i}"
    return "",f"Aave gov v3 payload #{i} (mainnet PayloadsController)"

CRISES=[("Black Thursday",dt.date(2020,3,12)),("Terra/UST",dt.date(2022,5,9)),("FTX",dt.date(2022,11,8)),("USDC depeg",dt.date(2023,3,11)),("Curve exploit",dt.date(2023,7,30))]
START=int(dt.datetime(2020,1,1,tzinfo=dt.timezone.utc).timestamp())
PCT_CLASSES={"ltv","liquidation_threshold","liquidation_bonus","reserve_factor","close_factor"}
def pct(r,v):
    if v=="" or v is None: return None
    if r["protocol"].startswith("aave"): return v/100.0 if r["unit"]=="bps" else None
    if r["protocol"]=="compound_v2":
        if r["param_class"]=="liquidation_bonus": return (v-1)*100
        if r["param_class"] in ("ltv","reserve_factor","close_factor"): return v*100
    if r["protocol"]=="compound_v3" and r["unit"].startswith("1e18") and r["param_class"] in ("ltv","liquidation_threshold","liquidation_bonus"): return v*100
    return None
out=[]
for r in rows:
    if r["timestamp"]<START: continue
    d=dt.datetime.fromtimestamp(r["timestamp"],dt.timezone.utc)
    r["date"]=d.strftime("%Y-%m-%d"); r["year"]=d.year
    r["symbol"]=symof(r["market"]); r["scope"]="emode_category" if r["market"].startswith("emode:") else ("protocol" if r["market"]=="comptroller" else "asset")
    o,n=pct(r,r["old"]),pct(r,r["new"])
    r["old_pct"]=o; r["new_pct"]=n; r["delta_pp"]=(n-o) if (o is not None and n is not None) else None
    r["proposal_link"],r["proposal_label"]=link(r["tx"])
    for k in ("old","new","old_pct","new_pct","delta_pp"):
        if isinstance(r[k],float): r[k]=round(r[k],6)
    r["governance_vote_exec"]=int(bool(r["proposal_label"]))
    dd=[(abs((d.date()-c).days),nm) for nm,c in CRISES]; m=min(dd)
    r["crisis_nearest"]=m[1]; r["days_to_nearest_crisis"]=(d.date()-dict(CRISES)[m[1]]).days
    r["within30_any"]=int(m[0]<=30)
    r["within30_after_only"]=int(any(0<=(d.date()-c).days<=30 for _,c in CRISES))
    r["large_collateral_change"]=int(r["param_class"] in ("ltv","liquidation_threshold") and not r["is_initial"] and r["delta_pp"] is not None and r["old_pct"]>0 and abs(r["delta_pp"])>=2)
    out.append(r)
# asset-level clustering for isolation: (protocol, asset) timeline of txs
tl=defaultdict(set)
for r in out: tl[(r["protocol"],r["market"])].add((r["timestamp"],r["tx"]))
for r in out:
    others=[t for t,x in tl[(r["protocol"],r["market"])] if x!=r["tx"] and abs(t-r["timestamp"])<=7*86400]
    r["isolated_7d"]=int(not others)
    r["clean_candidate"]=int(r["large_collateral_change"] and not r["within30_any"] and r["isolated_7d"])
if __name__=="__main__":
    flds=["date","scope","timestamp","block","protocol","market","symbol","parameter","param_class","old","new","old_pct","new_pct","delta_pp","unit","is_initial","tx","log_index","proposal_link","proposal_label","governance_vote_exec","large_collateral_change","within30_any","within30_after_only","crisis_nearest","days_to_nearest_crisis","isolated_7d","clean_candidate","note"]
    out.sort(key=lambda r:(r["timestamp"],r["log_index"]))
    with open(os.path.join(OUT,"risk_parameter_changes.csv"),"w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=flds,extrasaction="ignore"); w.writeheader(); w.writerows(out)
    print(len(out),"rows written")
