"""Model steps for Hyperliquid from the daily tables of hl_extract.py.   python3 -I hl_steps.py DAY_DIR CTX_DIR OUT.npz FIRST LAST CONTRACTS.txt

The driving price is the exchange's mark price once a minute, which triggers liquidations. Where the exchange's minute file does not list a contract (stocks, indices,
commodities) or a day is missing, it is the last trade of each minute.
One-minute bars are merged until the merged range exceeds 0.4% or the hour ends, as for Binance. Open interest is one-sided (longs). Its changes come from the
trades; its level comes from the exchange's own minute file where the contract is listed there (half of it, since the exchange adds longs and shorts), and
from the first trade on for contracts launched later. Nothing after LAST is read."""
import sys,os,io,time,glob,datetime as dt,numpy as np,pandas as pd,numba as nb,pyarrow.parquet as pq,urllib.request as u
from concurrent.futures import ProcessPoolExecutor,ThreadPoolExecutor
TH=.004;B='https://aws-public-blockchain.s3.us-east-2.amazonaws.com/v1.1/hyperliquid/parquet/asset_ctxs/date='
@nb.njit
def cut(hi,lo,hr,TH):
    n=len(hi);e=np.zeros(n,np.bool_);mx=hi[0];mn=lo[0]
    for i in range(n):
        mx=max(mx,hi[i]);mn=min(mn,lo[i])
        if i==n-1 or hr[i+1]!=hr[i] or mx-mn>TH:
            e[i]=True
            if i<n-1: mx=-1e9;mn=1e9
    return e
def ctx(a):
    d,out=a;f=f'{out}/{d}.parquet'
    if os.path.exists(f): return
    for i in range(5):
        try: b=u.urlopen(B+d+'/data.parquet',timeout=60).read();break
        except Exception as e:
            if getattr(e,'code',0) in(403,404): return
            time.sleep(2**i)
    else: return
    t=pq.ParquetFile(io.BytesIO(b)).read(columns=['time','coin','open_interest','mark_px','funding','oracle_px']).to_pandas();t['m']=t.time.values.astype('datetime64[m]').astype(np.int64);t.drop(columns='time').to_parquet(f,index=False)
def one(a):
    c,b,x,m0,m1=a;b=b.sort_values('m');s=max(m0,b.m.iloc[0]);ix=np.arange(s,m1);b=b.set_index('m').reindex(ix);cl=b.cl.ffill()
    if x is not None and len(x)>100: mk=x.set_index('m').mark_px.reindex(ix+1);mk.index=ix;cl=mk.where(mk>0).fillna(cl)   # the exchange's mark price at the end of the minute
    hi=lo=cl;   # liquidations follow the mark price, not the last trade: trades can fall two to three times as far
    d=b.doi.fillna(0).cumsum()
    if x is not None and len(x)>100:   # level from the exchange, changes from the trades, re-anchored once a day
        o=(x.set_index('m').open_interest/2).reindex(ix);k=(o-d.shift(1)).where(pd.Series(ix%1440==5,ix));off=k.ffill().bfill();oi=d+off;err=float((np.log((d.shift(1)+off.shift(1).bfill())/o)).abs().median())
    else: oi=d-min(d.min(),0);err=np.nan
    hr=ix//60;e=cut(np.log(hi.values.astype(float)),np.log(lo.values.astype(float)),hr,TH);g=np.concatenate([[0],np.cumsum(e)[:-1]])
    f=pd.DataFrame(dict(h=hr,n=np.full(len(ix),.2),hi=np.log(hi.values.astype(float)),lo=np.log(lo.values.astype(float)),c=np.log(cl.values.astype(float)),v=b.v.fillna(0).values.astype(float),oi=oi.values.astype(float),qL=b.lL.fillna(0).values.astype(float),qS=b.lS.fillna(0).values.astype(float)))
    f['oi']=f.oi.where(f.oi>0).ffill();return c,f.groupby(g).agg(dict(h='last',n='sum',hi='max',lo='min',c='last',v='sum',oi='last',qL='sum',qS='sum')).values,err
if __name__=='__main__':
    day,cd,out,a,b,cf=sys.argv[1:7];os.makedirs(cd,exist_ok=True);a,b=dt.date.fromisoformat(a),dt.date.fromisoformat(b);D=[str(a+dt.timedelta(i)) for i in range((b-a).days+1)];coins=open(cf).read().split()
    with ThreadPoolExecutor(6) as x: list(x.map(ctx,[(d,cd) for d in D]))
    X=[];Y=[]
    for d in D:
        t=pd.read_parquet(f'{day}/{d}.bars.parquet');t['coin']=t.coin.astype(str);X.append(t[t.coin.isin(coins)])
        if os.path.exists(f'{cd}/{d}.parquet'): t=pd.read_parquet(f'{cd}/{d}.parquet',columns=['coin','m','open_interest','mark_px']);Y.append(t[t.coin.isin(coins)])
    X=pd.concat(X).groupby(['coin','m'],as_index=False).agg(dict(hi='max',lo='min',cl='last',v='sum',doi='sum',lL='sum',lS='sum'));Y=pd.concat(Y).drop_duplicates(['coin','m']);m0,m1=int(X.m.min()),int(np.datetime64(D[-1],'m').astype(np.int64))+1440;gx,gy=dict(list(X.groupby('coin'))),dict(list(Y.groupby('coin')))
    with ProcessPoolExecutor(3) as x: R=list(x.map(one,[(c,gx[c],gy.get(c),m0,m1) for c in coins if c in gx]))
    N=max(len(r[1]) for r in R);A=np.full((len(R),N,9),np.nan)
    for i,(c,r,e) in enumerate(R): A[i,N-len(r):]=r
    np.savez_compressed(out,A=A,s=np.array([r[0] for r in R]),END=str(b));print(A.shape,'median gap of rebuilt open interest to the exchange: median %.4f, worst %.4f'%(np.nanmedian([r[2] for r in R]),np.nanmax([r[2] for r in R])),[r[0] for r in R][np.nanargmax([r[2] for r in R])])
