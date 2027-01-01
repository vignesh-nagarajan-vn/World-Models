"""Steps for the liquidation benchmark from Binance's public coin-margined dump.   perp_data.py RAW_DIR OUT.npz END

RAW_DIR holds SYMBOL.parquet (5-minute bars and open interest) and SYMBOL_liq.parquet (liquidation orders) written by fetch.py.
5-minute bars are merged until the merged high-low range exceeds 0.4% or the hour ends. Nothing dated END or later is read into the output."""
import sys,glob,os,numpy as np,pandas as pd,numba as nb
from concurrent.futures import ProcessPoolExecutor
TH=.004
@nb.njit
def cut(hi,lo,hr,TH):
    n=len(hi);e=np.zeros(n,np.bool_);mx=hi[0];mn=lo[0]
    for i in range(n):
        mx=max(mx,hi[i]);mn=min(mn,lo[i])
        if i==n-1 or hr[i+1]!=hr[i] or mx-mn>TH:
            e[i]=True
            if i<n-1: mx=-1e9;mn=1e9
    return e
def go(a):
    raw,s,END=a;d=pd.read_parquet(f'{raw}/{s}.parquet');d=d[(d.index<END)&(d.close>0)].astype(float);d['oi']=d.oi.where(d.oi>0).ffill(limit=12*72);d=d[d.oi.notna()]
    if len(d)<100: return s,np.zeros((0,9))
    l=pd.read_parquet(f'{raw}/{s}_liq.parquet');l=l[l.t<END].drop_duplicates();q=l.accumulated_fill_quantity.where(l.accumulated_fill_quantity>0,l.original_quantity).astype(float).values;b=l.t.dt.floor('5min').values
    for k,sd in(('qL','SELL'),('qS','BUY')): z=(l.side==sd).values;d[k]=pd.Series(q[z]).groupby(b[z]).sum().reindex(d.index).fillna(0).values
    hr=(d.index.values.astype('datetime64[h]')).astype(np.int64);e=cut(np.log(d.high.values),np.log(d.low.values),hr,TH);g=np.concatenate([[0],np.cumsum(e)[:-1]])
    return s,pd.DataFrame(dict(h=hr,n=np.ones(len(d)),hi=np.log(d.high.values),lo=np.log(d.low.values),c=np.log(d.close.values),v=d.volume.values,oi=d.oi.values,qL=d.qL.values,qS=d.qS.values)).groupby(g).agg(dict(h='last',n='sum',hi='max',lo='min',c='last',v='sum',oi='last',qL='sum',qS='sum')).values
if __name__=='__main__':
    raw,out,END=sys.argv[1:4];sy=sorted(os.path.basename(f)[:-12] for f in glob.glob(raw+'/[A-Z0-9]*_liq.parquet'));R=dict(ProcessPoolExecutor(4).map(go,[(raw,s,END) for s in sy]));R={s:r for s,r in R.items() if len(r)>3000};N=max(map(len,R.values()));A=np.full((len(R),N,9),np.nan)
    for i,r in enumerate(R.values()): A[i,N-len(r):]=r   # right aligned: the last step of every contract is the last step before END
    np.savez_compressed(out,A=A,s=np.array(list(R)),END=END);print(A.shape,'contracts',len(R),'filled %.2f'%np.isfinite(A[...,0]).mean())
