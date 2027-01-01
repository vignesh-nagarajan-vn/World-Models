"""Liquidation benchmark.   perp.py STEPS.npz SPLIT MODEL calm|all SEED OUT_DIR [--quick] [--lr X]

SPLIT dev : fit 2023-06-26..2023-12-31, score 2024-01-01..2024-05-31.   SPLIT test : fit 2023-06-26..2024-05-31, score 2024-06-01..2024-10-14.
Every model predicts, for each step, the share of open interest liquidated on each side, given history up to the previous step and the
step's own price range. calm: an hour whose whole range, highest to lowest price including the previous close, is 3% or more carries no loss. Models still see prices.
Models: fragility (ablations as suffixes, e.g. fragility-flat: flat, noerase, eraseall, norush, noassim, noadapt, heatmap, fresh, emb), and the sequence models of rivals.py."""
import sys,time,json,pickle,os,numpy as np,jax,jax.numpy as jnp,pandas as pd,core
from core import Cfg
H=lambda d:int(np.datetime64(d).astype('datetime64[h]').astype(int));CAP=.03
SPLITS=dict(dev=(H('2023-06-26'),H('2024-01-01'),H('2024-06-01')),test=(H('2023-06-26'),H('2024-06-01'),H('2024-10-15')))
class Data:
    def __init__(s,f,W):
        A=np.load(f)['A'];s.C,s.N,_=A.shape;h,n,hi,lo,c,v,oi,qL,qS=(A[...,k] for k in range(9));ok=np.isfinite(h);ok[:,1:]&=np.isfinite(h[:,:-1]);ok[:,0]=False;z=lambda a,d=0.:np.where(ok,a,d);c0=z(np.roll(c,1,1));o0=z(np.roll(oi,1,1),1.);s.ok=ok;s.o0=o0;s.hr=z(h,-1).astype(int)
        s.Y=np.stack([z(qL)/o0,z(qS)/o0],-1).clip(0,1);key=np.where(ok,np.arange(s.C)[:,None]*10**7+s.hr,-1);s.uk,inv=np.unique(key,return_inverse=True);s.inv=inv=inv.reshape(key.shape);G=lambda a,f:getattr(pd.Series(a.ravel()).groupby(inv.ravel()),f)().values
        p0=G(c0,'first');s.o1=G(o0,'first');s.HD=np.stack([G(z(lo,9e9),'min')-p0,p0-G(z(hi,-9e9),'max')],-1);s.HY=np.stack([G(z(qL),'sum')/s.o1,G(z(qS),'sum')/s.o1],-1).clip(0,1);s.hh=s.uk%10**7;s.val=s.uk>=0;s.quiet=(G(z(hi,-9e9),'max').clip(p0)-G(z(lo,9e9),'min').clip(None,p0))<CAP;s.calm=np.repeat(s.quiet[inv][...,None],2,-1)
        turn=z(np.minimum(v/o0,50)/10);rat=z(o0/np.where(ok,oi,1),1.);sw=lambda a,t=jnp.float32:jnp.array(np.swapaxes(a,0,1),t);s.Z=(sw(ok,bool),sw(c0/W),sw(z(c)/W),sw(z(lo/W,np.floor(c0/W)+9)),sw(z(hi/W,np.floor(c0/W)-9)),sw(rat),sw(turn),sw(z(n)),jnp.zeros((s.N,s.C,1)),sw(s.Y))
        dn,up=z(c0-lo).clip(0),z(hi-c0).clip(0);r=z(c-c0);vol=np.sqrt(pd.DataFrame((r**2).T).ewm(halflife=60).mean().shift().bfill().values.T);ld=lambda a:np.log(np.maximum(a,2e-4))+5
        s.now=sw(np.stack([dn*50,up*50,ld(dn),ld(up),np.log(np.maximum(z(n),1)),np.log(turn+1e-4)/3,np.log(vol+1e-4)+5,ld(dn/np.sqrt(np.maximum(z(n),1))),ld(up/np.sqrt(np.maximum(z(n),1)))],-1))   # the step itself
        s.past=sw(np.stack([r*50,np.log(rat).clip(-1,1)*10,dn*50,up*50,np.log(turn+1e-4)/3,np.log(vol+1e-4)+5,np.log(np.maximum(z(n),1)),(c-np.where(ok,c,np.nan)[:,-1:])*0 if False else z(np.sqrt(s.Y[...,0])*10),z(np.sqrt(s.Y[...,1])*10)],-1)) # what the state may absorb afterwards, past liquidations included
        s.lev=sw(c0);s.Yt=sw(s.Y)
    def hourly(s,R): return np.stack([np.bincount(s.inv.ravel(),(R[...,i]*s.o0*s.ok).ravel(),len(s.uk))/s.o1 for i in(0,1)],-1)
def fragility(D,flags,use,EP,verbose,seed=0):
    cfg=Cfg(flags=tuple(f for f in ('rush',)+flags if not('norush' in flags and f=='rush')),nx=0,ne=2 if 'emb' in flags else 0);p=core.init(cfg,D.C);key=jax.random.PRNGKey(seed);p={k:v+(.3*jax.random.normal(jax.random.fold_in(key,i),v.shape) if seed and k in('k','h','hv','rp','m') else 0) for i,(k,v) in enumerate(sorted(p.items()))};Ut=jnp.array(np.swapaxes(use,0,1),jnp.float32);w=np.where(use.any((0,2)))[0];a0,a1=w[0],w[-1]+1;B=1024;st=list(range(a0,a1,B));WU=min(a0,5000);tot=EP*len(st)
    def loss(p,M,Z,Y,U): M,o=core.run(p,cfg,M,Z);return (core.poisson(o,Y)*U).sum()+2e-3*core.rough(p)+2e-2*((p['c']**2).sum()+(p['e']**2).sum()),M
    upd=core.adam(loss);fw=jax.jit(lambda p,M,Z:core.run(p,cfg,M,Z));m=jax.tree.map(jnp.zeros_like,p);u=m;k=0;sl=lambda a,b:tuple(q[a:b] for q in D.Z)
    for e in range(EP):
        M,_=fw(p,core.start(p,cfg,D.C),sl(a0-WU,a0));L=0
        for a in st: k+=1;p,m,u,l,M=upd(p,m,u,k,.15*(.5+.5*np.cos(np.pi*k/tot))+.004,jax.lax.stop_gradient(M),sl(a,a+B),D.Yt[a:a+B],Ut[a:a+B]);L+=float(l)
        if verbose: print(e,round(L,3),flush=True)
    _,o=fw(p,core.start(p,cfg,D.C),D.Z);return p,np.swapaxes(np.asarray(o),0,1)
def table(D,HR,lo,hi):
    te=D.val&(D.hh>=lo)&(D.hh<hi);o={}
    for sd,nm in((0,'long'),(1,'short')):
        for a in(.02,.04,.07): q=te&(D.HD[:,sd]<-a);y,r=D.HY[q,sd],np.minimum(HR[q,sd],1);o[f'{nm}>{a}']=dict(n=int(q.sum()),d2=float(core.d2(y,r)),mae=float(100*np.abs(y-r).mean()),ratio=float(r.sum()/y.sum()))
    return o
if __name__=='__main__':
    f,split,model,mode,seed,out=sys.argv[1:7];seed=int(seed);quick='--quick' in sys.argv;t0=time.time();D=Data(f,Cfg().W);T0,T1,T2=SPLITS[split];trn=(D.hr>=T0)&(D.hr<T1)&D.ok;use=trn[...,None]&(D.calm if mode=='calm' else True)*np.ones(2,bool)
    if model.startswith('fragility'): p,R=fragility(D,tuple(model.split('-')[1:]),use,4,True,seed);info={}
    else: import rivals;p,R,info=rivals.fit(D,model,use,T1-24*45,seed,quick,float(sys.argv[sys.argv.index('--lr')+1]) if '--lr' in sys.argv else None)
    HR=D.hourly(R);tab=table(D,HR,T1,T2);os.makedirs(out,exist_ok=True);tag=f'{out}/{model}_{mode}_{seed}';te=D.val&(D.hh>=T1)&(D.hh<T2);np.savez_compressed(tag+'.npz',key=D.uk[te],pred=HR[te].astype(np.float32),y=D.HY[te].astype(np.float32),drop=D.HD[te].astype(np.float32));pickle.dump(jax.tree.map(np.asarray,p),open(tag+'.pkl','wb'));json.dump(dict(model=model,mode=mode,seed=seed,split=split,seconds=round(time.time()-t0),nparam=int(sum(np.size(x) for x in jax.tree.leaves(p))),info=info,table=tab),open(tag+'.json','w'),indent=1)
    print(model,mode,seed,{k:(v['n'],round(v['d2'],3),round(v['mae'],3),round(v['ratio'],2)) for k,v in tab.items()},round(time.time()-t0),'s')
