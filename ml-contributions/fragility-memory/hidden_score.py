"""Scores with the running hour hidden, and intervals.   python3 hidden_score.py ROOT OUT.json GROUP=DIR[,DIR...] ...

Score: share of Poisson deviance explained in hours whose price moved more than x against the side (falls: longs, rises: shorts); 1 is perfect, 0 is the average.
A model with several seeds is scored by its mean deviance over seeds. Intervals: 4,000 resamples of whole days, the same days for both models of a pair.
The best rival is picked after the fact by its score, separately for each group, side and threshold, which favours the rivals."""
import sys,glob,os,json,numpy as np
dev=lambda y,p:2*(y*np.log(np.maximum(y,1e-12)/np.maximum(p,1e-9))-(y-p));NB=4000
def load(root,dirs):
    R={}
    for i,d in enumerate(dirs):
        for f in sorted(glob.glob(f'{root}/{d}/*.npz')):
            m,mode,seed=os.path.basename(f)[:-4].rsplit('_',2);m=m.split('_')[0];z=np.load(f);R.setdefault((m,mode),{}).setdefault(int(seed),{})[i]=(z['key']%10**7,z['pred'],z['y'],z['drop'],z['key']//10**7+1000*i)
    return R
def score(R,nd,sides=(0,1),thr=(.04,.07),B=None):
    """per model: deviance by day, for each side and threshold"""
    O={}
    for sd in sides:
        for x in thr:
            T={};ref=None
            for m,S in R.items():
                L=[]
                for s,P in S.items():
                    if len(P)<nd: continue
                    h,p,y,dr=(np.concatenate([P[i][j] for i in range(nd)]) for j in range(4));q=(dr[:,sd]<-x)&(h>0);r=np.minimum(p[q,sd],1);L.append((dev(y[q,sd].astype(float),r),r.sum()));cur=(h[q]//24,y[q,sd].astype(float))
                if not L: continue
                if ref is None: ref=cur
                assert len(cur[0])==len(ref[0]) and np.allclose(cur[1],ref[1]);T[m]=(np.mean([a for a,_ in L],0),np.mean([b for _,b in L]),[float(a.sum()) for a,_ in L])
            if ref is None or len(ref[0])<20: continue
            D,y=ref;u,i=np.unique(D,return_inverse=True);g=lambda v:np.bincount(i,v,len(u));rng=np.random.default_rng(0);W=rng.multinomial(len(u),np.ones(len(u))/len(u),NB);yl,Y,n=g(y*np.log(np.maximum(y,1e-12))),g(y),g(np.ones(len(y)));null=lambda W:2*(W@yl-(W@Y)*np.log(np.maximum(W@Y,1e-12)/np.maximum(W@n,1)));N1=null(np.ones((1,len(u))))[0];NW=null(W)
            O[f"{('fall','rise')[sd]}>{x}"]=dict(hours=len(y),days=len(u),real=float(y.sum()),N1=N1,NW=NW,W=W,M={m:dict(d2=1-a.sum()/N1,ratio=float(b/y.sum()),seeds=[round(float(1-c/N1),3) for c in cs],day=g(a)) for m,(a,b,cs) in T.items()})
    return O
def gap(c,a,b): d=c['M'][b]['day']-c['M'][a]['day'];return [float(d.sum()/c['N1'])]+[float(x) for x in np.quantile((c['W']@d)/c['NW'],(.025,.975))]
if __name__=='__main__':
    root,out=sys.argv[1:3];J={}
    for g in sys.argv[3:]:
        g,ds=g.split('=');ds=ds.split(',');O=score(load(root,ds),len(ds));J[g]={}
        for k,c in O.items():
            M=c['M'];riv=[m for m in M if not m[0].startswith('ours')];r=dict(hours=c['hours'],days=c['days'],real=c['real'],models={'|'.join(m):dict(d2=round(v['d2'],4),ratio=round(v['ratio'],3),seeds=v['seeds']) for m,v in M.items()},gaps={})
            for mode in('calm','all'):
                if ('ours',mode) not in M: continue
                for nm,pool in((f'best {mode}',[m for m in riv if m[1]==mode]),('best any',riv)):
                    if pool: b=max(pool,key=lambda m:M[m]['d2']);r['gaps'][f'ours|{mode} - {nm}']=dict(rival='|'.join(b),gap=[round(x,4) for x in gap(c,('ours',mode),b)])
            J[g][k]=r;print(g,k,'hours',c['hours'],'days',c['days'],'\n   '+'\n   '.join('%-22s %.3f total %.2f %s'%('|'.join(m),v['d2'],v['ratio'],v['seeds'] if len(v['seeds'])>1 else '') for m,v in sorted(M.items(),key=lambda q:-q[1]['d2'])));[print('     ',a,'=',z['rival'],z['gap']) for a,z in r['gaps'].items()]
    json.dump(J,open(out,'w'),indent=1)
