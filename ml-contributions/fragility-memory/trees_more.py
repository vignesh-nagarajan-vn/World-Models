"""Trees and the log-linear model on the contracts never seen and on the second test, which trees.py does not cover.   trees_more.py STEPS_TEST.npz RUN_DIR SPLIT:STEPS.npz:OUT_DIR ...
Added after the second test was frozen. Refits with the settings trees.py chose and saved, and stops unless the refit reproduces its saved predictions.
SPLIT is test (2024-06-01 to 2024-10-14) or hole (2024-03-10 to 2024-06-08)."""
import sys,json,os,warnings;warnings.filterwarnings('ignore')
import numpy as np,lightgbm as lgb
from trees import *
from perp import H
f,runs=sys.argv[1:3];D=Data(f,Cfg().W);F=features(f,D.uk);T0,T1,T2=SPLITS['test'];TV=min(T1,int(D.hh[D.val&(D.hh<T1)].max())+1);te=D.val&(D.hh>=T1)&(D.hh<T2);J=[]
for a in sys.argv[3:]: sp,g,o=a.split(':');E=Data(g,Cfg().W);os.makedirs(o,exist_ok=True);J.append((sp,E,features(g,E.uk),o,(T1,T2) if sp=='test' else (H('2024-03-10'),H('2024-06-09'))))
P=dict(subsample=.7,subsample_freq=1,colsample_bytree=.7,objective='poisson',n_jobs=2,verbose=-1,random_state=0)
for mode in('calm','all'):
    info=json.load(open(f'{runs}/gbm_{mode}_0.json'))['info'];old={n:np.load(f'{runs}/{n}_{mode}_0.npz')['pred'] for n in('gbm','loglinear')};R={(n,i):np.zeros_like(J[i][1].HY) for n in old for i in range(len(J))}
    for sd in(0,1):
        tr=D.val&(D.hh>=T0)&(D.hh<T1)&(D.HD[:,sd]<-.003);tr&=D.quiet if mode=='calm' else True;va=tr&(D.hh>=TV-24*45);tt=tr&~va;y=D.HY[:,sd]*1e3;nl,mc,lr=info[str(sd)]['gbm']
        b=lgb.LGBMRegressor(n_estimators=800,learning_rate=lr,num_leaves=nl,min_child_samples=mc,**P).fit(F[tt],y[tt],eval_set=[(F[va],y[va])],callbacks=[lgb.early_stopping(50,verbose=False)]);m=lgb.LGBMRegressor(n_estimators=max(b.best_iteration_,20),learning_rate=lr,num_leaves=nl,min_child_samples=mc,**P).fit(F[tr],y[tr])
        med=F[tt].median();l=make_pipeline(StandardScaler(),PoissonRegressor(alpha=info[str(sd)]['loglinear'],max_iter=300)).fit(F.fillna(med)[tr],y[tr]);pr=dict(gbm=lambda X:m.predict(X)/1e3,loglinear=lambda X:np.minimum(l.predict(X.fillna(med))/1e3,1))
        for n in old:
            e=np.abs(pr[n](F[te])-old[n][:,sd]);print(mode,sd,n,'largest difference to the saved predictions %.1e'%e.max(),flush=True);assert e.max()<1e-4*max(1,old[n][:,sd].max())
            for i,q in enumerate(J): R[n,i][:,sd]=pr[n](q[2])
    for (n,i),HR in R.items():
        sp,E,_,o,(a,b)=J[i];t=E.val&(E.hh>=a)&(E.hh<b);tab=table(E,HR,a,b);json.dump(dict(model=n,mode=mode,seed=0,split=sp,table=tab),open(f'{o}/{n}_{mode}_0.json','w'),indent=1);np.savez_compressed(f'{o}/{n}_{mode}_0.npz',key=E.uk[t],pred=HR[t].astype(np.float32),y=E.HY[t].astype(np.float32),drop=E.HD[t].astype(np.float32));print(os.path.basename(o),sp,n,mode,{k:(v['n'],round(v['d2'],3),round(v['ratio'],2)) for k,v in tab.items() if '4' in k},flush=True)
