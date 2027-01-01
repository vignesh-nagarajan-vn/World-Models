"""Do calm hours contain what crashes are made of?   calm_range.py STEPS.npz SPLIT OUT.json
For hours with a fall of more than x: share of steps, and of liquidated volume, whose speed and depth lie inside the calm training range."""
import sys,json,numpy as np;from perp import Data,SPLITS;D=Data(sys.argv[1],.005);T0,T1,T2=SPLITS[sys.argv[2]];A=np.load(sys.argv[1])['A'];n=np.where(D.ok,A[...,1],1);c0=np.where(D.ok,np.roll(A[...,4],1,1),0);dn=np.where(D.ok,c0-A[...,3],0).clip(0);sp=dn/np.sqrt(n);HD=D.HD[D.inv][...,0]
# depth: how far the low of the step is under the highest price of the past 30 days of steps
c=np.where(D.ok,A[...,2],-1e9);B=3000;dd=np.zeros_like(c)
import pandas as pd
mx=pd.DataFrame(c.T).rolling(B,min_periods=1).max().values.T;dd=np.where(D.ok,mx-A[...,3],0)
tr=D.ok&(D.hr>=T0)&(D.hr<T1)&D.calm[...,0]&(dn>0);te=D.ok&(D.hr>=T1)&(D.hr<T2);q=D.Y[...,0]*D.o0;o=dict(calm_steps=int(tr.sum()),speed_max=float(sp[tr].max()),speed_999=float(np.quantile(sp[tr],.999)),depth_max=float(dd[tr].max()),depth_999=float(np.quantile(dd[tr],.999)),hour_cap=.03)
for x in(.04,.07,.1):
    k=te&(HD<-x)&(dn>0);s=D.Y[...,0];o[f'>{x}']=dict(steps=int(k.sum()),**{nm:dict(steps=float(g[k].mean()),volume=float((s*(g&k)).sum()/(s*k).sum())) for nm,g in(('speed seen in calm',sp<=sp[tr].max()),('speed under calm 99.9%',sp<=np.quantile(sp[tr],.999)),('depth seen in calm',dd<=dd[tr].max()),('hour range seen in calm',D.calm[...,0]))})
json.dump(o,open(sys.argv[3],'w'),indent=1);print(json.dumps(o,indent=1))
