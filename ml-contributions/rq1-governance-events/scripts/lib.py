import requests, json, os, time, hashlib
from Crypto.Hash import keccak
SP=os.environ["SP"]; RAW=os.path.join(SP,"raw")
BASE="https://eth.blockscout.com/api"
def t0(s): return "0x"+keccak.new(digest_bits=256,data=s.encode()).hexdigest()
def _get(url,params,tries=60):
    for i in range(tries):
        try:
            time.sleep(9.0)
            r=requests.get(url,params=params,timeout=90)
            if r.status_code==200:
                j=r.json()
                if "Too many requests" in str(j.get("message","")):
                    print("429-in-body, sleeping 600",flush=True); time.sleep(600); continue
                return j
            if r.status_code==429:
                try: w=int(r.headers.get("x-ratelimit-reset","600000"))/1000.0
                except Exception: w=600
                w=min(max(w,30),3600)+5
                print("429, sleeping",int(w),flush=True); time.sleep(w); continue
            if r.status_code in (502,503,504): time.sleep(30); continue
            return {"status":"0","message":f"http {r.status_code}","result":[]}
        except Exception as e:
            print("exc",str(e)[:80],flush=True); time.sleep(30)
    raise RuntimeError("failed "+str(params))
def logs(address,topic0,lo,hi,topics=None):
    """fetch all logs; split range when 1000 cap hit. returns list of dicts"""
    p={"module":"logs","action":"getLogs","fromBlock":lo,"toBlock":hi,"address":address}
    if topic0: p["topic0"]=topic0
    try: j=_get(BASE,p,tries=40)
    except RuntimeError:
        if hi-lo<2000: raise
        mid=(lo+hi)//2
        return logs(address,topic0,lo,mid)+logs(address,topic0,mid+1,hi)
    res=j.get("result") if isinstance(j.get("result"),list) else []
    if len(res)>=1000 and hi>lo:
        mid=(lo+hi)//2
        return logs(address,topic0,lo,mid)+logs(address,topic0,mid+1,hi)
    return res
def cached(name,fn):
    f=os.path.join(RAW,name+".json")
    if os.path.exists(f): return json.load(open(f))
    d=fn(); json.dump(d,open(f,"w")); return d
def latest():
    j=_get(BASE,{"module":"block","action":"eth_block_number"}); return int(j["result"],16)

def logs_chunked(address,topic0,lo,hi,step=1000000):
    out=[]
    for a in range(lo,hi+1,step):
        out+=logs(address,topic0,a,min(a+step-1,hi))
    return out
