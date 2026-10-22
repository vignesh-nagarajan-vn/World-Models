import json, os, glob, datetime, csv
from collections import defaultdict
from lib import RAW, t0
from sigs import SIG

def load(n):
    f=os.path.join(RAW,n+".json")
    return json.load(open(f)) if os.path.exists(f) else []
def words(d): 
    d=d[2:]; return [int(d[i:i+64],16) for i in range(0,len(d),64)]
def addr_t(t): return "0x"+t[-40:] if t else None
def addr_w(d,i): return "0x"+d[2:][i*64+24:(i+1)*64]
def ts(l): return int(l["timeStamp"],16)
def blk(l): return int(l["blockNumber"],16)
def li(l): return int(l["logIndex"],16) if l["logIndex"]!="0x" else 0
def key(l): return (blk(l),li(l))

rows=[]   # dict rows
LIST={}   # (protocol,asset)->listing timestamp
WEEK=7*86400
def fresh(protocol,asset,t): 
    lt=LIST.get((protocol,asset)); return lt is not None and 0<=t-lt<=WEEK
def add(l,protocol,market,param,pclass,old,new,initial=False,unit="",extra=""):
    rows.append(dict(timestamp=ts(l),block=blk(l),log_index=li(l),tx=l["transactionHash"],protocol=protocol,market=market,
                     parameter=param,param_class=pclass,old=old,new=new,is_initial=int(initial),unit=unit,note=extra))

# ---------------- Aave v2 / v3 --------------------
def decode_aave(name,protocol,v3):
    logs=sorted(load(name),key=key)
    st=defaultdict(dict)  # asset -> param -> value
    inited=set()
    for l in logs:
        sig=SIG.get(l["topics"][0]); 
        if not sig: continue
        asset=addr_t(l["topics"][1]) if l["topics"][1] else None
        w=words(l["data"]) if l["data"]!="0x" else []
        s=st[asset]
        if sig.startswith("ReserveInitialized"):
            inited.add(asset); LIST[(protocol,asset)]=ts(l)
            if not v3: s["irm"]=addr_w(l["data"],2)
            else: s["irm"]=None
        elif sig.startswith("CollateralConfigurationChanged"):
            ltv,lt,bonus=w[0],w[1],w[2]
            first = "cc" not in s
            for pn,pc,v in (("ltv","ltv",ltv),("liquidation_threshold","liquidation_threshold",lt),("liquidation_bonus","liquidation_bonus",bonus-10000 if bonus>=10000 else bonus)):
                o=s.get(pn)
                if o is None:
                    if fresh(protocol,asset,ts(l)): add(l,protocol,asset,pn,pc,"",v,True,"bps")
                    elif v!=0: add(l,protocol,asset,pn,pc,0,v,False,"bps","old=0 default after init")
                elif o!=v: add(l,protocol,asset,pn,pc,o,v,False,"bps")
                s[pn]=v
            s["cc"]=1
        elif sig.startswith("ReserveFactorChanged"):
            if v3: o,n=w[0],w[1]
            else: o,n=s.get("rf"),w[0]
            if not v3 and o is None:
                if fresh(protocol,asset,ts(l)): add(l,protocol,asset,"reserve_factor","reserve_factor","",n,True,"bps")
                elif n!=0: add(l,protocol,asset,"reserve_factor","reserve_factor",0,n,False,"bps","old=0 default after init")
            elif o!=n: add(l,protocol,asset,"reserve_factor","reserve_factor",o,n,False,"bps")
            s["rf"]=n
        elif sig.startswith("ReserveInterestRateStrategyChanged"):
            if v3: o,n=addr_w(l["data"],0),addr_w(l["data"],1)
            else: o,n=s.get("irm"),addr_w(l["data"],0)
            if o!=n: add(l,protocol,asset,"interest_rate_strategy","interest_rate_model",o or "",n,o is None and fresh(protocol,asset,ts(l)),"address")
            s["irm"]=n
        elif sig.startswith("BorrowCapChanged") or sig.startswith("SupplyCapChanged"):
            pn="borrow_cap" if sig.startswith("Borrow") else "supply_cap"
            add(l,protocol,asset,pn,pn,w[0],w[1],False,"whole tokens")
        elif sig.startswith("ReserveInterestRateDataChanged"):
            ww=words(l["data"]); tup="/".join(str(x) for x in ww[2:6]); o=s.get("ird")
            if o!=tup: add(l,protocol,asset,"interest_rate_data (optimal/base/slope1/slope2 bps)","interest_rate_model",o or "",tup,o is None and fresh(protocol,asset,ts(l)),"bps tuple","" if o else "first data event for asset (migration to IRM v2 or listing)")
            s["ird"]=tup
        elif sig.startswith("EModeCategoryAdded"):
            cid="emode:"+str(int(l["topics"][1],16)); se=st[cid]
            for pn,v in (("emode_ltv",w[0]),("emode_liquidation_threshold",w[1]),("emode_liquidation_bonus",w[2]-10000 if w[2]>=10000 else w[2])):
                pc=pn.replace("emode_","")
                o=se.get(pn)
                if o is None: add(l,protocol,cid,pn,pc,"",v,True,"bps","first event for e-mode category")
                elif o!=v: add(l,protocol,cid,pn,pc,o,v,False,"bps")
                se[pn]=v
        elif sig.startswith("LiquidationProtocolFeeChanged"):
            add(l,protocol,asset,"liquidation_protocol_fee","other",w[0],w[1],False,"bps")
        elif sig.startswith("DebtCeilingChanged"):
            add(l,protocol,asset,"debt_ceiling","other",w[0],w[1],False,"USD cents")
for n,p,v3 in [("aave_v2_main_cfg","aave_v2_main",False),("aave_v2_amm_cfg","aave_v2_amm",False),("aave_v3_core_cfg","aave_v3_core",True),("aave_v3_lido_cfg","aave_v3_prime",True)]:
    decode_aave(n,p,v3)

# ---------------- Compound v2 --------------------
M=10**16  # 1e18 mantissa -> percent *? we store mantissa/1e16 = percent
for l in load("comp_listed"): LIST[("compound_v2",addr_w(l["data"],0))]=ts(l)
for l in sorted(load("comp_cf"),key=key):
    w=words(l["data"]); c=addr_w(l["data"],0)
    add(l,"compound_v2",c,"collateral_factor","ltv",w[1]/1e18,w[2]/1e18,fresh("compound_v2",c,ts(l)) and w[1]==0 or w[1]==0 and fresh("compound_v2",c,ts(l)),"fraction")
for l in sorted(load("comp_li"),key=key):
    w=words(l["data"]); add(l,"compound_v2","comptroller","liquidation_incentive","liquidation_bonus",w[0]/1e18,w[1]/1e18,False,"fraction (1+bonus)")
for l in sorted(load("comp_cl"),key=key):
    w=words(l["data"]); add(l,"compound_v2","comptroller","close_factor","close_factor",w[0]/1e18,w[1]/1e18,False,"fraction")
bc={}
for l in sorted(load("comp_bc"),key=key):
    w=words(l["data"]); c=addr_t(l["topics"][1]) if l["topics"][1] else addr_w(l["data"],0); n=w[-1]; o=bc.get(c)
    add(l,"compound_v2",c,"borrow_cap","borrow_cap",o if o is not None else 0,n,fresh("compound_v2",c,ts(l)) and o is None,"underlying units (raw)","" if o is not None else "old=0 (uncapped)"); bc[c]=n
for f in glob.glob(os.path.join(RAW,"ctok_rf_*.json")):
    c="0x"+f.split("_0x")[1][:40]
    for l in sorted(json.load(open(f)),key=key):
        w=words(l["data"]); add(l,"compound_v2",c,"reserve_factor","reserve_factor",w[0]/1e18,w[1]/1e18,w[0]==0 and fresh("compound_v2",c,ts(l)),"fraction")
for f in glob.glob(os.path.join(RAW,"ctok_irm_*.json")):
    c="0x"+f.split("_0x")[1][:40]
    for l in sorted(json.load(open(f)),key=key):
        add(l,"compound_v2",c,"interest_rate_model","interest_rate_model",addr_w(l["data"],0),addr_w(l["data"],1),int(addr_w(l["data"],0),16)==0,"address")

# ---------------- Compound v3 --------------------
C3={ "SetSupplyKink":("supply_kink","interest_rate_model"),"SetSupplyPerYearInterestRateSlopeLow":("supply_slope_low","interest_rate_model"),
 "SetSupplyPerYearInterestRateSlopeHigh":("supply_slope_high","interest_rate_model"),"SetSupplyPerYearInterestRateBase":("supply_rate_base","interest_rate_model"),
 "SetBorrowKink":("borrow_kink","interest_rate_model"),"SetBorrowPerYearInterestRateSlopeLow":("borrow_slope_low","interest_rate_model"),
 "SetBorrowPerYearInterestRateSlopeHigh":("borrow_slope_high","interest_rate_model"),"SetBorrowPerYearInterestRateBase":("borrow_rate_base","interest_rate_model"),
 "SetStoreFrontPriceFactor":("storefront_price_factor","liquidation_bonus"),
 "UpdateAssetBorrowCollateralFactor":("borrow_collateral_factor","ltv"),"UpdateAssetLiquidateCollateralFactor":("liquidate_collateral_factor","liquidation_threshold"),
 "UpdateAssetLiquidationFactor":("liquidation_factor","liquidation_bonus"),"UpdateAssetSupplyCap":("supply_cap","supply_cap"),
 "SetBaseBorrowMin":("base_borrow_min","other"),"SetTargetReserves":("target_reserves","other")}
for l in sorted(load("comp_v3_cfg"),key=key):
    sig=SIG.get(l["topics"][0]); 
    if not sig: continue
    nm=sig.split("(")[0]
    if nm in C3:
        pn,pc=C3[nm]; comet=addr_t(l["topics"][1]); asset_level=nm.startswith("UpdateAsset")
        w=words(l["data"])
        mkt=comet+("/"+addr_t(l["topics"][2]) if asset_level else "")
        sc=1e18 if pn not in ("supply_cap","base_borrow_min","target_reserves") else 1
        add(l,"compound_v3",mkt,pn,pc,w[0]/sc if sc!=1 else w[0],w[1]/sc if sc!=1 else w[1],False,"1e18 fraction" if sc!=1 else "raw units")
    elif nm=="AddAsset": add(l,"compound_v3",addr_t(l["topics"][1]),"add_asset","listing","","(see tx)",True,"")
