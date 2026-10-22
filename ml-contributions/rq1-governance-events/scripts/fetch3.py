from lib import *
import json
HI=26221339
time.sleep(60*38)   # let the earlier rate-limit penalty expire
for name,addr,lo in [("comp_v3_cfg","0x316f9708bB98af7dA9c68C1C3b5e79039cD336E3",15000000),
                     ("aave_v3_core_cfg","0x64b761D848206f447Fe2dd461b0c635Ec39EbB27",16400000),
                     ("aave_v3_lido_cfg","0x342631c6CeFC9cfbf97b2fe4aa242A236e1fd517",20200000)]:
    d=cached(name,lambda: logs_chunked(addr,None,lo,HI)); print(name,len(d),flush=True)
from sigs import SIG
listed=json.load(open(os.path.join(RAW,"comp_listed.json")))
ctokens=sorted({"0x"+l["data"][-40:] for l in listed if l["data"]!="0x"})
for c in ctokens:
    for name,sig in [("rf","NewReserveFactor(uint256,uint256)"),("irm","NewMarketInterestRateModel(address,address)")]:
        d=cached(f"ctok_{name}_{c}",lambda: logs(c,t0(sig),9100000,HI))
    print(c,flush=True)
print("ALLDONE",flush=True)
