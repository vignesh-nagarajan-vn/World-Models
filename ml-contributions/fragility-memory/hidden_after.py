"""Checks made after the sealed test was scored. Post hoc, none is a prediction.   python3 hidden_after.py SCORES_MAIN OUT.json A=DIR,DIR B=... C=...
level: every model is multiplied by the one factor that makes its total right on the scored hours, so only the ranking across contracts and hours counts.
days: the lead over the best rival without the 1, 3, 5 and 10 days with the most liquidations, and the share of the amount on them.
quarters: the scores by quarter of 2026. pairs: a second interval that resamples contracts instead of days."""
import sys,json,numpy as np
from hidden_score import load,dev
root,out=sys.argv[1:3];J={}
for a in sys.argv[3:]:
    g,ds=a.split('=');ds=ds.split(',');R=load(root,ds);J[g]={}
    for sd,nm in((0,'fall>0.04'),(1,'rise>0.04')):
        P={};Y=None
        for m,S in R.items():
            L=[]
            for s,p in S.items():
                h,pr,y,dr,c=(np.concatenate([p[i][j] for i in range(len(ds))]) for j in range(5));q=(dr[:,sd]<-.04)&(h>0);L.append(np.minimum(pr[q,sd].astype(float),1));Y=(h[q]//24,y[q,sd].astype(float),c[q])
            P['|'.join(m)]=L
        D,y,c=Y;yb=y.mean();N=lambda k:dev(y[k],np.full(k.sum(),y[k].mean())).sum();al=np.ones(len(y),bool);E={m:np.mean([dev(y,p) for p in L],0) for m,L in P.items()};sc=lambda m,k:float(1-E[m][k].sum()/N(k));best=max((m for m in P if not m.startswith('ours')),key=lambda m:sc(m,al));o=J[g][nm]=dict(best=best)
        o['level']={m:round(float(1-np.mean([dev(y,np.minimum(p*y.sum()/p.sum(),1)).sum() for p in L])/N(al)),3) for m,L in P.items()}
        u,i=np.unique(D,return_inverse=True);amt=np.bincount(i,y);od=np.argsort(-amt);o['days']={}
        for n in(0,1,3,5,10):
            k=~np.isin(i,od[:n]);o['days'][n]=dict(amount_on_them=round(float(amt[od[:n]].sum()/amt.sum()),3),calm=round(sc('ours|calm',k),3),all=round(sc('ours|all',k),3),best=round(sc(best,k),3))
        import datetime;qt=np.array([(datetime.datetime(1970,1,1)+datetime.timedelta(days=int(d))).month for d in D])
        o['quarters']={f'Q{n+1}':dict(hours=int(k.sum()),**{m:round(sc(m,k),3) for m in('ours|calm','ours|all',best)}) for n in range(4) for k in[(qt-1)//3==n]}
        uc,ic=np.unique(c,return_inverse=True);W=np.random.default_rng(0).multinomial(len(uc),np.ones(len(uc))/len(uc),4000);b=lambda v:np.bincount(ic,v,len(uc));yl,Yc,n1=b(y*np.log(np.maximum(y,1e-12))),b(y),b(np.ones(len(y)));NW=2*(W@yl-(W@Yc)*np.log((W@Yc)/(W@n1)));o['by_contract']={m:[round(float(x),3) for x in(d.sum()/N(al),*np.quantile(W@d/NW,(.025,.975)))] for m in('ours|calm','ours|all') for d in[b(E[best]-E[m])]};o['won_contracts']={m:[int((b(E[best]-E[m])>0).sum()),len(uc)] for m in('ours|calm','ours|all')}
        print(g,nm,json.dumps({k:v for k,v in o.items() if k!='level'}));print('   level-free',sorted(o['level'].items(),key=lambda x:-x[1])[:7])
json.dump(J,open(out,'w'),indent=1)
