"""Gradient boosting and a log-linear model for the liquidation benchmark, with hand-made features.   trees.py STEPS.npz SPLIT OUT_DIR

Same hours, same labels and same validation rule (last 45 days of the fit period) as perp.py. Features: the hour's range, its fastest step,
turnover, past returns, distances from past highs and lows, volatility and open-interest changes over 1 h to 30 days, and past
liquidations over 1 h to 30 days, in total and per unit of price fall. One model per side."""
import sys,json,os,numpy as np,pandas as pd,lightgbm as lgb,warnings,core;warnings.filterwarnings('ignore')
from perp import Data,SPLITS,table,Cfg
from sklearn.linear_model import PoissonRegressor;from sklearn.preprocessing import StandardScaler;from sklearn.pipeline import make_pipeline
def features(f,uk):
    A=np.load(f)['A'];L=[]
    for i in range(len(A)):
        a=A[i];a=a[np.isfinite(a[:,0])];d=pd.DataFrame(a,columns=['h','n','hi','lo','c','v','oi','qL','qS']);d['sd']=d.lo-d.c.shift();d['su']=d.hi-d.c.shift();d['s1']=d.sd/np.sqrt(d.n);d['u1']=d.su/np.sqrt(d.n)
        g=d.groupby('h').agg(hi=('hi','max'),lo=('lo','min'),c=('c','last'),v=('v','sum'),oi=('oi','last'),msd=('sd','min'),msu=('su','max'),fs=('s1','min'),fu=('u1','max'),ns=('n','size'),qL=('qL','sum'),qS=('qS','sum'));c=g.c;q=np.log(g.oi);F=pd.DataFrame(index=g.index);F['r']=c.diff();F['dn']=g.lo-c.shift();F['up']=g.hi-c.shift()
        for k in('msd','msu','fs','fu','ns'): F[k]=g[k]
        F['turn']=np.log(g.v/g.oi.shift()+1e-6);F['turn24']=np.log((g.v/g.oi.shift()).rolling(24).mean()+1e-6);lv=np.log(g.v+1);F['v']=lv-lv.rolling(168,min_periods=24).mean();lL,lS=(g.qL/g.oi.shift()).shift(),(g.qS/g.oi.shift()).shift();DN,UP=(-F.dn.clip(upper=0)).shift(),F.up.clip(lower=0).shift()
        for k in(1,4,24,72,168,720):
            F[f'r{k}']=c.shift().diff(k);F[f'q{k}']=q.shift().diff(k);F[f'mn{k}']=c.shift()-g.lo.shift().rolling(k,min_periods=1).min();F[f'mx{k}']=g.hi.shift().rolling(k,min_periods=1).max()-c.shift();F[f's{k}']=c.shift().diff().rolling(max(k,2)).std()
            a,b=lL.rolling(k,min_periods=1).sum(),lS.rolling(k,min_periods=1).sum();F[f'L{k}']=np.log(a+1e-6);F[f'S{k}']=np.log(b+1e-6);F[f'Ld{k}']=np.log(a+1e-6)-np.log((DN**2).rolling(k,min_periods=1).sum()+1e-6);F[f'Su{k}']=np.log(b+1e-6)-np.log((UP**2).rolling(k,min_periods=1).sum()+1e-6)
        F['ldn']=np.log(np.maximum(-F.dn,1e-4));F['lup']=np.log(np.maximum(F.up,1e-4));F['key']=i*10**7+F.index.astype(int);L.append(F)
    return pd.concat(L).set_index('key').reindex(uk).replace([np.inf,-np.inf],np.nan)
dev=lambda y,p:2*(y*np.log(np.maximum(y,1e-12)/np.maximum(p,1e-9))-(y-p)).sum()
if __name__=='__main__':
    f,split,out=sys.argv[1:4];D=Data(f,Cfg().W);F=features(f,D.uk);T0,T1,T2=SPLITS[split];TV=min(T1,int(D.hh[D.val&(D.hh<T1)].max())+1);   # amendment 1: last fit hour with data, the archive has no open interest from 2024-03-04 to 2024-06-08
    os.makedirs(out,exist_ok=True);te=D.val&(D.hh>=T1)&(D.hh<T2)
    for mode in('calm','all'):
        R={'gbm':np.zeros_like(D.HY),'loglinear':np.zeros_like(D.HY)};info={}
        for sd in(0,1):
            tr=D.val&(D.hh>=T0)&(D.hh<T1)&(D.HD[:,sd]<-.003);tr&=D.quiet if mode=='calm' else True;va=tr&(D.hh>=TV-24*45);tt=tr&~va;y=D.HY[:,sd]*1e3;best=None
            for nl,mc,lr in((7,500,.05),(15,200,.03),(31,100,.05),(63,50,.03)):
                m=lgb.LGBMRegressor(n_estimators=800,learning_rate=lr,num_leaves=nl,min_child_samples=mc,subsample=.7,subsample_freq=1,colsample_bytree=.7,objective='poisson',n_jobs=2,verbose=-1,random_state=0).fit(F[tt],y[tt],eval_set=[(F[va],y[va])],callbacks=[lgb.early_stopping(50,verbose=False)]);s=dev(y[va],m.predict(F[va]))
                if best is None or s<best[0]: best=(s,m,(nl,mc,lr))
            nl,mc,lr=best[2];n=max(best[1].best_iteration_,20);R['gbm'][:,sd]=lgb.LGBMRegressor(n_estimators=n,learning_rate=lr,num_leaves=nl,min_child_samples=mc,subsample=.7,subsample_freq=1,colsample_bytree=.7,objective='poisson',n_jobs=2,verbose=-1,random_state=0).fit(F[tr],y[tr]).predict(F)/1e3;   # refit on the whole fit period
            med=F[tt].median();X=F.fillna(med);bl=None
            for al in(1e-3,1e-2,.1,1.,10.):
                m=make_pipeline(StandardScaler(),PoissonRegressor(alpha=al,max_iter=300)).fit(X[tt],y[tt]);s=dev(y[va],np.minimum(m.predict(X[va]),1e3))
                if bl is None or s<bl[0]: bl=(s,m,al)
            bl=(bl[0],make_pipeline(StandardScaler(),PoissonRegressor(alpha=bl[2],max_iter=300)).fit(X[tr],y[tr]),bl[2]);R['loglinear'][:,sd]=np.minimum(bl[1].predict(X)/1e3,1);info[sd]=dict(gbm=best[2],loglinear=bl[2])
        for n,HR in R.items():
            tab=table(D,HR,T1,T2);json.dump(dict(model=n,mode=mode,seed=0,split=split,info=info,table=tab),open(f'{out}/{n}_{mode}_0.json','w'),indent=1);np.savez_compressed(f'{out}/{n}_{mode}_0.npz',key=D.uk[te],pred=HR[te].astype(np.float32),y=D.HY[te].astype(np.float32),drop=D.HD[te].astype(np.float32));print(n,mode,{k:(v['n'],round(v['d2'],3),round(v['mae'],3),round(v['ratio'],2)) for k,v in tab.items()},flush=True)
