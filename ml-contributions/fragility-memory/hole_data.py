"""Second test: fill the hole in the coin-margined open interest (2024-03-04 to 2024-06-08) from the same coin's USDT-margined market.   hole_data.py RAW_DIR USDT_DIR NEW_RAW_DIR

Coin-margined open interest counts contracts of a fixed dollar size. Inside the hole it is set to its last value times the change of the dollar open interest
of the coin's USDT-margined perpetual since then. Coins without that market keep the last value. Contracts with no open interest before the hole are left out.
Prints how far the filled series is from the real one where the archive resumes (2024-06-09). Liquidation orders are copied unread."""
import sys,glob,os,shutil,numpy as np,pandas as pd
raw,um,new=sys.argv[1:4];os.makedirs(new,exist_ok=True);A,B=pd.Timestamp('2024-03-04'),pd.Timestamp('2024-06-09');err=[];flat=[]
for f in sorted(glob.glob(raw+'/*_liq.parquet')):
    s=os.path.basename(f)[:-12];d=pd.read_parquet(f'{raw}/{s}.parquet');o=d.oi.where(d.oi>0);before=o[(o.index<A)&(o.index>=A-pd.Timedelta('3D'))].dropna()
    if not len(before): continue
    c=s.split('USD_')[0];u=glob.glob(f'{um}/{c}USDT*.parquet');t0=before.index[-1]
    if u: v=pd.read_parquet(u[0]).oiv.astype(float);v=v.where(v>0).reindex(d.index,method='ffill',limit=36);k=v/v.asof(t0)
    else: k=pd.Series(1.,d.index);flat.append(s)
    est=before.iloc[-1]*k;h=(d.index>t0)&(d.index<B);d.loc[h,'oi']=est[h].astype('float32');r=o[(o.index>=B)&(o.index<B+pd.Timedelta('1D'))].dropna()
    if len(r): err.append(np.log(est.asof(r.index[0])/r.iloc[0]))
    d.to_parquet(f'{new}/{s}.parquet');shutil.copy(f,f'{new}/{s}_liq.parquet')
e=np.array(err);print('contracts',len(glob.glob(new+'/*_liq.parquet')),'without a USDT market',len(flat),'| filled over real on 2024-06-09: median ratio %.2f, middle half %.2f to %.2f, n %d'%(np.exp(np.median(e)),*np.exp(np.quantile(e,(.25,.75))),len(e)))
