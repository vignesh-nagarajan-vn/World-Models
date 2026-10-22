from lib import *
HI=26221339
targets={
 "aave_v2_main_cfg":("0x311Bb771e4F8952E6Da169b425E7e92d6Ac45756",11000000),
 "aave_v2_amm_cfg":("0x23A875eDe3F1030138701683e42E9b16A7F87768",11000000),
 "aave_v3_core_cfg":("0x64b761D848206f447Fe2dd461b0c635Ec39EbB27",16000000),
 "aave_v3_lido_cfg":("0x342631c6CeFC9cfbf97b2fe4aa242A236e1fd517",18000000),
 "comp_v3_cfg":("0x316f9708bB98af7dA9c68C1C3b5e79039cD336E3",15000000),
}
from collections import Counter
for k,(a,lo) in targets.items():
    d=cached(k,lambda: logs(a,None,lo,HI))
    c=Counter(l["topics"][0] for l in d)
    print(k,len(d),dict(c))
