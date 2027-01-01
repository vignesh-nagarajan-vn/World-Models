"""Boosted trees and a log-linear model on hourly features, with the running hour hidden: the price path of the hour, and everything else from before it.

  python3 hidden_trees.py STEPS.npz FIT_FROM FIT_TO SCORE_FROM SCORE_TO OUT_DIR [STEPS_NEW.npz OUT_NEW ...]
Each side has its own model, fitted on hours with a move of more than 0.3% against it. Settings are chosen on the last 30 days of the fit period."""
import sys,json,os,numpy as np,pandas as pd,lightgbm as lgb,warnings;warnings.filterwarnings('ignore');sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from hidden import Data,H,table
from sklearn.linear_model import PoissonRegressor;from sklearn.preprocessing import StandardScaler;from sklearn.pipeline import make_pipeline
def features(f,uk):
    A=np.load(f)['A'];L=[]
    for i in range(len(A)):
        a=A[i];a=a[np.isfinite(a[:,0])];d=pd.DataFrame(a,columns=['h','n','hi','lo','c','v','oi','qL','qS']);d['sd']=d.lo-d.c.shift();d['su']=d.hi-d.c.shift();d['s1']=d.sd/np.sqrt(d.n.clip(.2));d['u1']=d.su/np.sqrt(d.n.clip(.2))
        g=d.groupby('h').agg(hi=('hi','max'),lo=('lo','min'),c=('c','last'),v=('v','sum'),oi=('oi','last'),msd=('sd','min'),msu=('su','max'),fs=('s1','min'),fu=('u1','max'),ns=('n','size'),qL=('qL','sum'),qS=('qS','sum'));c=g.c;q=np.log(g.oi);F=pd.DataFrame(index=g.index);F['r']=c.diff();F['dn']=np.minimum(g.lo-c.shift(),0);F['up']=np.maximum(g.hi-c.shift(),0)
        for k in('msd','msu','fs','fu','ns'): F[k]=g[k]
        to=(g.v/g.oi.shift()).shift();F['turn1']=np.log(to+1e-6);F['turn24']=np.log(to.rolling(24,min_periods=1).mean()+1e-6);lv=np.log(g.v+1).shift();F['v']=lv-lv.rolling(168,min_periods=24).mean();lL,lS=(g.qL/g.oi.shift()).shift(),(g.qS/g.oi.shift()).shift();DN,UP=(-F.dn).shift(),F.up.shift()
        for k in(1,4,24,72,168,720):
            F[f'r{k}']=c.shift().diff(k);F[f'q{k}']=q.shift().diff(k);F[f'mn{k}']=c.shift()-g.lo.shift().rolling(k,min_periods=1).min();F[f'mx{k}']=g.hi.shift().rolling(k,min_periods=1).max()-c.shift();F[f's{k}']=c.shift().diff().rolling(max(k,2)).std()
            F[f'nl{k}']=np.maximum(-F.dn-F[f'mn{k}'],0);F[f'nh{k}']=np.maximum(F.up-F[f'mx{k}'],0)   # how far the hour goes beyond the old extreme
            x,b=lL.rolling(k,min_periods=1).sum(),lS.rolling(k,min_periods=1).sum();F[f'L{k}']=np.log(x+1e-6);F[f'S{k}']=np.log(b+1e-6);F[f'Ld{k}']=np.log(x+1e-6)-np.log((DN**2).rolling(k,min_periods=1).sum()+1e-6);F[f'Su{k}']=np.log(b+1e-6)-np.log((UP**2).rolling(k,min_periods=1).sum()+1e-6)
        F['ldn']=np.log(np.maximum(-F.dn,1e-4));F['lup']=np.log(np.maximum(F.up,1e-4));F['key']=i*10**7+F.index.astype(int);L.append(F)
    return pd.concat(L).set_index('key').reindex(uk).replace([np.inf,-np.inf],np.nan)
dev=lambda y,p:2*(y*np.log(np.maximum(y,1e-12)/np.maximum(p,1e-9))-(y-p)).sum()
if __name__=='__main__':
    f,a,b,a2,c,out=sys.argv[1:7];quietly='quiet' in sys.argv;more=[x for x in sys.argv[7:] if x!='quiet'];T0,T1,S0,S1=H(a),H(b),H(a2),H(c);S=[(Data(f),f,out)]+[(Data(x),x,y) for x,y in zip(more[::2],more[1::2])];D=S[0][0];FF=[features(g,d.uk) for d,g,_ in S];F=FF[0];quiet=np.bincount(D.inv.ravel(),((~D.calm)&D.ok).ravel(),len(D.uk))==0
    for mode in('calm','all'):
        R={m:[np.zeros_like(d.HY) for d,_,_ in S] for m in('gbm','loglinear')}
        for sd in(0,1):
            tr=D.val&(D.hh>=T0)&(D.hh<T1)&(D.HD[:,sd]<-.003)&(quiet if mode=='calm' else True);va=tr&(D.hh>=T1-24*30);tt=tr&~va;y=D.HY[:,sd]*1e3;best=None
            for nl,mc,lr in((7,500,.05),(15,200,.03),(31,100,.05),(63,50,.03)):
                kw=dict(learning_rate=lr,num_leaves=nl,min_child_samples=mc,subsample=.7,subsample_freq=1,colsample_bytree=.7,objective='poisson',n_jobs=1,verbose=-1,random_state=0);m=lgb.LGBMRegressor(n_estimators=800,**kw).fit(F[tt],y[tt],eval_set=[(F[va],y[va])],callbacks=[lgb.early_stopping(50,verbose=False)]);s=dev(y[va],m.predict(F[va]))
                if best is None or s<best[0]: best=(s,max(m.best_iteration_,20),kw)
            m=lgb.LGBMRegressor(n_estimators=best[1],**best[2]).fit(F[tr],y[tr]);[R['gbm'][j].__setitem__((slice(None),sd),m.predict(x)/1e3) for j,x in enumerate(FF)];med=F[tt].median();X=F.fillna(med);bl=None
            for al in(1e-3,1e-2,.1,1.,10.):
                m=make_pipeline(StandardScaler(),PoissonRegressor(alpha=al,max_iter=300)).fit(X[tt],y[tt]);s=dev(y[va],np.minimum(m.predict(X[va]),1e3))
                if bl is None or s<bl[0]: bl=(s,al)
            m=make_pipeline(StandardScaler(),PoissonRegressor(alpha=bl[1],max_iter=300)).fit(X[tr],y[tr]);[R['loglinear'][j].__setitem__((slice(None),sd),np.minimum(m.predict(x.fillna(med))/1e3,1)) for j,x in enumerate(FF)]
        for n,P in R.items():
            for j,(d,_,o) in enumerate(S): os.makedirs(o,exist_ok=True);te=d.val&(d.hh>=S0)&(d.hh<S1);np.savez_compressed(f'{o}/{n}_{mode}_0.npz',key=d.uk[te],pred=P[j][te].astype(np.float32),y=d.HY[te].astype(np.float32),drop=d.HD[te].astype(np.float32));print(n,mode,o,*(['scored'] if quietly else ['HIDDEN',table(d,P[j],S0,S1)]),flush=True)
