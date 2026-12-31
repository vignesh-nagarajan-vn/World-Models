"""Daily position books of MakerDAO and Liquity v1, rebuilt from raw logs with the published rules and no learned parameter.

    python books.py LOG_DIR OUT_DIR [--end YYYY-MM-DD]

A book is, per open position: its liquidation drop h (the log price fall at which the protocol's own rule fires), the collateral m sold
when it does (in ETH at today's prices), and the raw state (collateral, debt, ids) that agent models need. At the trigger price the
debt is worth c * spot, so Maker sells the share min(1, 1.13 * spot / price) of the collateral. Checks: urn balances never go negative,
and every on-chain liquidation hits a position this rule calls unsafe.
Left out: Liquity's recovery mode (liquidation below the system's own ratio once that is under 150%), its pending redistributions, and
the fact that its liquidated collateral goes to the Stability Pool, whose depositors may or may not sell. Maker's liquidation ceilings and
auctions. All Maker collaterals share the shock and the ETH impact slope.
"""
import sys,os,glob,re,collections
import numpy as np, pyarrow.parquet as pq, pyarrow as pa, pyarrow.compute as pc
VAT='0x35d1b3f3d7966a1dfe207aa4514c12a259a0492b';SPOT='0x65c79fcb50ca1594b025960e539ed7a9a6d434a3'
TM='0xa39739ef8b0231dbfa0dcda07d7e29faabcf4bb2';BO='0x24179cd81c9e782a4096035f7ec97fb8b783e007';PF='0x4c517d4e2c851ca76d7ec94b805269df0f2201de'
FROB,FORK,GRAB,FOLD,FILE,POKE='0x76088703','0x870c616d','0x7bab3f40','0xb65337df','0x1a0b287e','0xdfd7467e'
TROVE,PRICE='0xc3770d65','0x4d29de21'
VOL=re.compile(r'^(ETH|WBTC|WSTETH|RETH|RENBTC|LINK|UNI|YFI|AAVE|ZRX|BAT|LRC|BAL|MANA|COMP|MATIC|KNC|GNO|CRVV1ETHSTETH)-[A-Z]$')
ns=lambda x:bytes.fromhex(x).rstrip(b'\0').decode(errors='replace')
def sg(x):
    v=int(x,16); return v-(1<<256) if v>>255 else v
class State:
    def __init__(s): s.urn={};s.rate=collections.defaultdict(lambda:1.0);s.spot={};s.val={};s.trove={};s.eth=None;s.neg=0;s.n=collections.Counter();s.ids={};s.ilk={}
    def move(s,k,di,da):
        a=s.urn.get(k,(0,0)); b=(a[0]+di,a[1]+da); s.neg+=b[0]<0 or b[1]<0
        if b==(0,0): s.urn.pop(k,None)
        else: s.urn[k]=b
    def apply(s,ad,tp,da):
        g=tp[0][:10]
        if ad==VAT:
            w=lambda i:da[2+64*2+8+64*i:2+64*2+8+64*(i+1)]          # i-th calldata word of the LogNote payload
            if g==GRAB:
                k=(ns(tp[1][2:]),tp[2][-40:]);ink,art=s.urn.get(k,(0,0));ok=ink*s.spot.get(k[0],0)<art*s.rate[k[0]]*(1+1e-12);s.n[('rule','fired_unsafe' if ok else 'fired_safe')]+=1
            if g in(FROB,GRAB): s.move((ns(tp[1][2:]),tp[2][-40:]),sg(w(4)),sg(w(5)))
            elif g==FORK:
                i=ns(tp[1][2:]);x,y=sg(w(3)),sg(w(4)); s.move((i,tp[2][-40:]),-x,-y); s.move((i,tp[3][-40:]),x,y)
            elif g==FOLD: s.rate[ns(tp[1][2:])]+=sg(w(2))/1e27
            elif g==FILE:
                if ns(tp[2][2:])!='spot': return
                s.spot[ns(tp[1][2:])]=int(w(2),16)/1e27
            else: return
        elif ad==SPOT and g==POKE: s.val[ns(da[2:66])]=int(da[66:130],16)/1e18
        elif g==TROVE and ad in(TM,BO):
            d,c=int(da[2:66],16)/1e18,int(da[66:130],16)/1e18; u=tp[1][-40:]
            if d==0 and c==0: s.trove.pop(u,None)
            else: s.trove[u]=(c,d)
        elif ad==PF and g==PRICE: s.eth=int(da[2:66],16)/1e18
        else: return
        s.n[(ad[:6],g)]+=1
    def idx(s,k): return s.ids.setdefault(k,len(s.ids))
    def iid(s,i): return s.ilk.setdefault(i,len(s.ilk))
    def maker(s):
        e=s.val.get('ETH-A'); R=[]
        if not e: return None
        for (i,u),(ink,art) in s.urn.items():
            if art<=0 or ink<=0 or not VOL.match(i) or i not in s.spot: continue
            sp=s.spot[i];c=ink/1e18;d=art/1e18*s.rate[i];p=s.val.get(i)
            if d<100 or sp<=0 or not p: continue
            R.append((s.idx((i,u)),np.log(c*sp/d),c*p*min(1.,1.13*sp/p)/e,c,d,p,p/sp,s.iid(i)))
        return np.array(R),e
    def liquity(s):
        e=s.eth or s.val.get('ETH-A')
        if not s.trove or not e: return None
        return np.array([(s.idx(('LQTY',u)),np.log(c*e/(1.1*d)),c,c,d,e,1.1,0) for u,(c,d) in s.trove.items() if d>0 and c>0]),e
KEEP=pa.array([x+'0'*(66-len(x)) for x in (FROB,FORK,GRAB,FOLD,FILE)])
def main(src,out,end='9999'):
    os.makedirs(out,exist_ok=True);S=State();man=[]
    for f in sorted(glob.glob(src+'/*.parquet')):
        d=os.path.basename(f)[:10]
        if d>end: break
        t=pq.read_table(f,columns=['address','topics','data','block_number','log_index'])
        t0=pc.list_element(t['topics'],0);mk=pc.or_(pc.not_equal(t['address'],VAT),pc.is_in(t0,value_set=KEEP));t=t.filter(mk).sort_by([('block_number','ascending'),('log_index','ascending')])
        for a,tp,da in zip(t['address'].to_pylist(),t['topics'].to_pylist(),t['data'].to_pylist()): S.apply(a,tp,da)
        o={}
        for nm,b in (('maker',S.maker()),('liquity',S.liquity())):
            if b is not None and len(b[0]): o[nm]=b[0].astype(np.float64);o[nm+'_eth']=b[1]
        px=np.full(len(S.ilk),np.nan)
        for i,j in S.ilk.items(): px[j]=S.val.get(i,np.nan)
        o['maker_px']=px
        if len(o)>1: np.savez_compressed(f'{out}/{d}.npz',**o)
        man.append((d,len(o.get('maker',())),len(o.get('liquity',())),o.get('maker_eth'),o.get('liquity_eth')))
    print(len(man),'days; negative-balance events',S.neg);print({f'{k[0]}:{k[1]}':v for k,v in S.n.items()})
    for m in man[::max(1,len(man)//12)]+man[-1:]: print(m)
if __name__=='__main__': main(sys.argv[1],sys.argv[2],*(sys.argv[4:5] if '--end' in sys.argv else ()))
