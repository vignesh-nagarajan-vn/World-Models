from lib import *
from sigs import SIG
import json
HI=26221339
COMP="0x3d9819210A31b4961b30EF54bE2aeD79B9c9Cd3B"
def T(s): return t0(s)
for name,sig in [("comp_cf","NewCollateralFactor(address,uint256,uint256)"),("comp_li","NewLiquidationIncentive(uint256,uint256)"),("comp_cl","NewCloseFactor(uint256,uint256)"),("comp_bc","NewBorrowCap(address,uint256)"),("comp_listed","MarketListed(address)")]:
    d=cached(name,lambda: logs(COMP,T(sig),7700000,HI)); print(name,len(d),flush=True)
# governors
for name,addr,sig,lo in [("gov_aave_v2_exec","0xEC568fffba86c094cf06b22134B23074DFE2252c","ProposalExecuted(uint256,address)",11000000),
    ("gov_comp_bravo_exec","0xc0Da02939E1441F497fd74F78cE7Decb17B66529","ProposalExecuted(uint256)",12000000),
    ("gov_comp_alpha_exec","0xc0dA01a04C3f3E0be433606045bB7017A7323E38","ProposalExecuted(uint256)",9000000),
    ("gov_aave_v3_payload_exec","0xdAbad81aF85554E9ae636395611C58F7eC1aAEc5","PayloadExecuted(uint40)",18000000)]:
    d=cached(name,lambda: logs(addr,T(sig),lo,HI)); print(name,len(d),flush=True)
listed=json.load(open(os.path.join(RAW,"comp_listed.json")))
ctokens=sorted({"0x"+l["data"][-40:] if l["data"]!="0x" else None for l in listed}-{None})
print(len(ctokens),"ctokens",flush=True)
for c in ctokens:
    for name,sig in [("rf","NewReserveFactor(uint256,uint256)"),("irm","NewMarketInterestRateModel(address,address)")]:
        d=cached(f"ctok_{name}_{c}",lambda: logs(c,T(sig),9100000,HI))
    print(c,flush=True)
