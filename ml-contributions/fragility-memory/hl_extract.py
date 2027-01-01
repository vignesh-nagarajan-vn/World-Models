"""One pass over every Hyperliquid fill in the AWS public blockchain archive.   python3 -I hl_extract.py OUT_DIR FIRST_DAY LAST_DAY [WORKERS]

Keyless HTTPS, one day at a time, files held in memory and never stored. Writes three tables per day:
  bars   per contract and minute: highest, lowest and last trade price, volume, change of open interest, liquidated longs and shorts (contracts)
  liq    every fill that belongs to a liquidated trader: time, side, size, prices, realised profit (which reveals the entry price), position before
  pos    per contract and trader: position before the first and after the last fill of the day, bought and sold size and value, realised profit
Traders are kept as 63-bit hashes of their public address; none is published. Spot pairs (names with @ or /) and outcome markets (#) are left out."""
import sys,io,os,re,time,hashlib,datetime as dt,urllib.request as u,numpy as np,pandas as pd,pyarrow as pa,pyarrow.parquet as pq,pyarrow.compute as pc
from concurrent.futures import ProcessPoolExecutor,ThreadPoolExecutor
B='https://aws-public-blockchain.s3.us-east-2.amazonaws.com/';P='v1.1/hyperliquid/parquet/fills/date='
def get(k,n=6):
    for i in range(n):
        try: return u.urlopen(B+k,timeout=90).read()
        except Exception:
            if i==n-1: raise
            time.sleep(2**i)
def keys(d): return re.findall(r'<Key>([^<]*)</Key>',get('?list-type=2&prefix='+P+d+'/').decode())
COL=['time','coin','user','side','sz','px','start_position','closed_pnl','liquidation.liquidated_user','liquidation.mark_px','liquidation.method']
fl=lambda c:pc.cast(c,pa.float64()).to_numpy(zero_copy_only=False)
def part(b):
    """one hourly file to its three partial tables"""
    f=pq.ParquetFile(io.BytesIO(b),read_dictionary=['coin','user','side']);out=[]
    for g in range(f.num_row_groups):
        t=f.read_row_group(g,columns=COL,use_threads=False);c=t['coin'].combine_chunks();c=c.chunk(0) if isinstance(c,pa.ChunkedArray) else c;nm=np.array(c.dictionary.to_pylist());ci=c.indices.to_numpy(zero_copy_only=False);okc=np.array([not any(q in s for q in'@/#+') for s in nm],bool);k=okc[ci]
        if not k.any(): continue
        us=t['user'].combine_chunks();us=us.chunk(0) if isinstance(us,pa.ChunkedArray) else us;ud=np.array([int(s[2:18],16)>>1 for s in us.dictionary.to_pylist()],np.int64);ui=us.indices.to_numpy(zero_copy_only=False);sd=t['side'].combine_chunks();sd=sd.chunk(0) if isinstance(sd,pa.ChunkedArray) else sd;buy=(np.array(sd.dictionary.to_pylist())=='B')[sd.indices.to_numpy(zero_copy_only=False)]
        L=t['liquidation'].combine_chunks();L=L.chunk(0) if isinstance(L,pa.ChunkedArray) else L;lu=L.field('liquidated_user') if L.null_count==0 else pc.struct_field(L,'liquidated_user');isl=pc.is_valid(lu).to_numpy(zero_copy_only=False);own=np.zeros(len(ci),bool)
        if isl.any(): ix=np.where(isl)[0];own[ix]=ud[ui[ix]]==np.array([int(s[2:18],16)>>1 for s in lu.take(pa.array(ix)).to_pylist()],np.int64)
        d=pd.DataFrame(dict(t=pc.cast(t['time'],pa.timestamp('ms','UTC')).combine_chunks().cast(pa.int64()).to_numpy(zero_copy_only=False),c=ci,u=ud[ui],b=buy,sz=fl(t['sz']),px=fl(t['px']),p0=fl(t['start_position']),pnl=fl(t['closed_pnl']),own=own,i=np.arange(len(ci))))[k]
        d['sg']=np.where(d.b,d.sz,-d.sz);d['p1']=d.p0+d.sg;d['m']=d.t//60000;d['doi']=d.p1.clip(0)-d.p0.clip(0);d['v']=np.where(d.b,d.sz,0);d['lL']=np.where(d.own&~d.b,d.sz,0);d['lS']=np.where(d.own&d.b,d.sz,0)
        a=d.groupby(['c','m'],sort=True).agg(hi=('px','max'),lo=('px','min'),cl=('px','last'),v=('v','sum'),doi=('doi','sum'),lL=('lL','sum'),lS=('lS','sum')).reset_index();a['coin']=nm[a.c]
        q=d[d.own];qq=pd.DataFrame(dict(t=q.t,coin=nm[q.c],u=q.u,buy=q.b,sz=q.sz,px=q.px,p0=q.p0,pnl=q.pnl,mark=fl(pc.struct_field(L,'mark_px').take(pa.array(q.i.values))),back=np.array(pc.struct_field(L,'method').take(pa.array(q.i.values)).to_pylist(),object)=='backstop'))
        d['nb']=np.where(d.b,d.sz*d.px,0);d['ns']=np.where(d.b,0,d.sz*d.px);d['qs']=np.where(d.b,0,d.sz);e=d.groupby(['c','u'],sort=False).agg(t0=('t','first'),p0=('p0','first'),t1=('t','last'),p1=('p1','last'),qb=('v','sum'),nb=('nb','sum'),qs=('qs','sum'),ns=('ns','sum'),pnl=('pnl','sum')).reset_index();e['coin']=nm[e.c];out.append((a.drop(columns='c'),qq,e.drop(columns='c')))
    return out
def merge(O):
    a=pd.concat([o[0] for o in O]).groupby(['coin','m'],sort=True).agg(hi=('hi','max'),lo=('lo','min'),cl=('cl','last'),v=('v','sum'),doi=('doi','sum'),lL=('lL','sum'),lS=('lS','sum')).reset_index()
    e=pd.concat([o[2] for o in O]).sort_values('t0',kind='stable').groupby(['coin','u'],sort=False);e=e.agg(p0=('p0','first'),p1=('p1','last'),qb=('qb','sum'),nb=('nb','sum'),qs=('qs','sum'),ns=('ns','sum'),pnl=('pnl','sum'),t1=('t1','max')).reset_index();return a,pd.concat([o[1] for o in O],ignore_index=True),e
def day(a):
    d,out=a;f=f'{out}/{d}'
    if os.path.exists(f+'.pos.parquet'): return d,0,0
    T=time.time();K=keys(d);O=[];n=0
    with ThreadPoolExecutor(2) as x:
        fu=[];K=list(K)
        for i,k in enumerate(K):   # two files ahead, so memory stays small
            fu.append(x.submit(get,k))
            if i>=2: b=fu[i-2].result();fu[i-2]=None;n+=len(b);O+=part(b)
        for j in range(max(len(K)-2,0),len(K)): b=fu[j].result();fu[j]=None;n+=len(b);O+=part(b)
    A,L,E=merge(O)
    for c in('hi','lo','cl','v','doi','lL','lS'): A[c]=A[c].astype(np.float64 if c=='doi' else np.float32)
    for c in('p0','p1','qb','nb','qs','ns','pnl'): E[c]=E[c].astype(np.float32)
    for q in(A,L,E): q['coin']=q.coin.astype('category')
    A.to_parquet(f+'.bars.parquet',index=False);L.to_parquet(f+'.liq.parquet',index=False);E.to_parquet(f+'.pos.parquet.tmp',index=False);os.rename(f+'.pos.parquet.tmp',f+'.pos.parquet');return d,n/1e6,time.time()-T
if __name__=='__main__':
    out,a,b=sys.argv[1:4];w=int(sys.argv[4]) if len(sys.argv)>4 else 3;os.makedirs(out,exist_ok=True);a,b=dt.date.fromisoformat(a),dt.date.fromisoformat(b);D=[str(a+dt.timedelta(i)) for i in range((b-a).days+1)]
    with ProcessPoolExecutor(w) as x:
        for r in x.map(day,[(d,out) for d in D]): print('%s %.0f MB %.0f s'%r,flush=True)
