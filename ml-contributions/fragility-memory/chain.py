"""Stress-test benchmark: infer the hidden liquidation map from daily totals, score it against the real positions.
chain.py CHAIN.npz SPLIT MODEL calm|all SEED OUT_DIR

Training label: the share of debt whose liquidation price was crossed on a day, given that day's price fall. One number per market and day.
Question at test time: if the price fell by d tomorrow, what share of debt would be liquidated? The truth comes from every open position.
SPLIT dev: fit before 2021-07-01, score 2021-07-01..2022-06-30.  test: fit before 2022-07-01, score 2022-07-01..2026-12-28.
calm: days with a fall of 10% or more carry no loss.   Models: fragility[-flags], gbm (monotone in the drop), loglinear, gru, ssm, mean (training-average map, which has seen the truth)."""
import sys,json,os,time,numpy as np,jax,jax.numpy as jnp,pandas as pd,core
from core import Cfg
from scipy.stats import spearmanr
SP=dict(dev=('2021-07-01','2022-07-01'),test=('2022-07-01','2027-01-01'))
class Data:
    def __init__(s,f):
        z=np.load(f);s.D,s.P,s.B,s.T,s.L,s.N,s.DEL=(z[k] for k in('D','P','B','T','L','N','DEL'));s.C,s.n=s.P.shape;lp=np.log(s.P);ok=np.isfinite(lp)&np.isfinite(s.B);ok[:,1:]&=np.isfinite(lp[:,:-1])&np.isfinite(s.B[:,:-1]);ok[:,0]=False;s.ok=ok;s.lp=np.where(np.isfinite(lp),lp,0);z=lambda a,d=0.:np.where(ok,a,d);s.r=z(s.lp-np.roll(s.lp,1,1));s.rat=z(np.roll(s.B,1,1)/np.where(ok,s.B,1),1.)
def fragility(D,flags,use,cfgk):
    cfg=Cfg(W=.02,G=160,KN=12,dmin=.02,dmax=3.,h0=-4.,hv0=-3.,ne=2,flags=('certain','noadapt')+flags,**cfgk);ok=D.ok;p0=np.where(ok,np.roll(D.lp,1,1),0)/cfg.W;p1=np.where(ok,D.lp,0)/cfg.W;lo=np.where(ok,np.minimum(p0,p1),np.floor(p0)+2);hi=np.floor(p0)-2;T=lambda a:jnp.array(a.T,jnp.float32)
    Z=(jnp.array(ok.T),T(p0),T(p1),T(lo),T(hi),T(D.rat),T(np.abs(np.log(D.rat))),T(np.where(ok,1.,0)),jnp.zeros((D.n,D.C,1)),jnp.stack([T(D.L),0*T(D.L)],-1));Y,U=T(D.L),T(use)
    def loss(p): _,o=core.run(p,cfg,core.start(p,cfg,D.C),Z);return (core.poisson(o[...,0],Y)*U).sum()+5e-3*core.rough(p)+.3*(p['e']**2).sum(),0
    p=core.init(cfg,D.C);upd=core.adam(loss);m=jax.tree.map(jnp.zeros_like,p);u=m;E=120
    for k in range(1,E+1): p,m,u,l,_=upd(p,m,u,k,.15*(.5+.5*np.cos(np.pi*k/E))+.003)
    def g(S,z): S,o=core.cell(p,cfg)(S,z);return S,S[0][:,0]
    M=np.asarray(jax.lax.scan(g,core.start(p,cfg,D.C),Z)[1]).swapaxes(0,1);q=-np.log(1-D.DEL)/cfg.W;f=p1-np.floor(p1);return np.stack([(M*np.clip(q[i]-f[...,None]-np.arange(cfg.G)+1,0,1)).sum(-1) for i in range(len(q))],-1)
def frame(D):
    R=[]
    for c in range(D.C):
        lp=pd.Series(np.where(np.isfinite(D.P[c]),D.lp[c],np.nan));lb=pd.Series(np.log(D.B[c]));F=pd.DataFrame(dict(c=c,t=np.arange(D.n)))
        for h in(1,3,7,30,90,365): F[f'r{h}']=lp.diff(h);F[f'q{h}']=lb.diff(h);F[f'mn{h}']=lp-lp.rolling(h+1,min_periods=1).min();F[f'mx{h}']=lp.rolling(h+1,min_periods=1).max()-lp;F[f's{h}']=lp.diff().rolling(max(h,3),min_periods=2).std();F[f'L{h}']=pd.Series(D.L[c]).rolling(h,min_periods=1).sum()
        F['lb']=lb;F['drop']=np.r_[D.r[c][1:],0];F['y']=np.r_[D.L[c][1:],0];F['use']=False;R.append(F)
    return pd.concat(R,ignore_index=True).replace([np.inf,-np.inf],np.nan)
def tabular(D,name,use):
    import lightgbm as lgb,warnings;warnings.filterwarnings('ignore');from sklearn.linear_model import PoissonRegressor;from sklearn.preprocessing import StandardScaler;from sklearn.pipeline import make_pipeline
    X=frame(D);fe=[a for a in X.columns if a not in('c','t','y','use')];nx=np.zeros_like(use);nx[:,:-1]=use[:,1:];tr=nx.ravel();va=tr&(X.t%7<2).values;tt=tr&~va;y=X.y.values*1e3;dev=lambda y,p:2*(y*np.log(np.maximum(y,1e-9)/np.maximum(p,1e-9))-(y-p)).sum();best=None;med=X[tr][fe].median();aug=lambda Q:np.c_[Q[fe].fillna(med).values,np.log(np.maximum(-Q['drop'],1e-3))]
    if name=='gbm':
        for nl,mc in((7,20),(15,50),(31,20)):
            m=lgb.LGBMRegressor(n_estimators=600,learning_rate=.03,num_leaves=nl,min_child_samples=mc,subsample=.7,subsample_freq=1,colsample_bytree=.6,objective='poisson',monotone_constraints=[-1 if a=='drop' else 0 for a in fe],verbose=-1,n_jobs=2).fit(X[tt][fe],y[tt],eval_set=[(X[va][fe],y[va])],callbacks=[lgb.early_stopping(40,verbose=False)]);s=dev(y[va],m.predict(X[va][fe]));
            if best is None or s<best[0]: best=(s,);bp=m.get_params();bi=m.best_iteration_
    else:
        for al in(1e-2,.1,1.,10.):
            m=make_pipeline(StandardScaler(),PoissonRegressor(alpha=al,max_iter=500)).fit(aug(X[tt]),y[tt]);s=dev(y[va],np.minimum(m.predict(aug(X[va])),1e3));
            if best is None or s<best[0]: best=(s,);ba=al
    best=(0,(lambda m:(lambda Q:m.predict(Q[fe])))(lgb.LGBMRegressor(**{**bp,'n_estimators':max(bi,20)}).fit(X[tr][fe],y[tr]))) if name=='gbm' else (0,(lambda m:(lambda Q:m.predict(aug(Q))))(make_pipeline(StandardScaler(),PoissonRegressor(alpha=ba,max_iter=500)).fit(aug(X[tr]),y[tr])))   # refit on every fit day
    o=[]
    for d in D.DEL: X['drop']=np.log(1-d);o.append(np.minimum(best[1](X)/1e3,1).reshape(D.C,D.n))
    return np.stack(o,-1)
def neural(D,name,use,seed):
    import rivals;z=lambda a:jnp.array(np.where(D.ok,a,0).T,jnp.float32);v=np.sqrt(pd.DataFrame((D.r**2).T).ewm(halflife=20).mean().values.T);lb=np.where(D.ok,np.log(np.where(D.ok,D.B,1))-17,0);X=jnp.stack([z(D.r)*10,z(np.log(D.rat).clip(-1,1))*10,z(np.sqrt(D.L))*3,z(np.log(v+1e-3)+3),z(lb)/3,z(np.ones_like(lb))],-1)
    def now(dr,t): d=jnp.maximum(-dr,1e-3);return jnp.stack([d*5,jnp.log(d)+3,t[0],t[1],t[2],0*d,0*d,0*d,0*d],-1)   # the head reads the drop and today's slow variables
    lag=lambda a:np.concatenate([a[:,:1]*0,a[:,:-1]],1);ctx=[z(lag(np.log(v+1e-3)+3)),z(lag(lb))/3,z(lag(np.log(np.where(D.ok,D.N,1)+1)))*0];Nw=now(z(D.r),ctx);day=np.arange(D.n);va=use&(day%7<2);tr=use&~va;Y=jnp.stack([z(D.L)]*2,-1);Um=lambda u:jnp.stack([jnp.array(u.T,jnp.float32),jnp.zeros((D.n,D.C))],-1);Ut,Uv=Um(tr),Um(va);best=None
    def loss(p): r,_=rivals.predict(name,p,rivals.s0(name,D.C),X,Nw);return (core.poisson(r,Y)*Ut).sum()+1e-3*sum((x**2).sum() for x in jax.tree.leaves(p)),(core.poisson(r,Y)*Uv).sum()
    upd=core.adam(loss,b2=.99,clip=1.)
    for lr in(1e-3,4e-3,1.5e-2):
        p=rivals.init(name,jax.random.PRNGKey(seed),X.shape[-1],9);m=jax.tree.map(jnp.zeros_like,p);u=m
        for k in range(1,301):
            q,m,u,l,V=upd(p,m,u,k,lr*min(1,k/20)*(.5+.5*np.cos(np.pi*k/300))+1e-6)
            if np.isfinite(V) and (best is None or V<best[0]): best=(float(V),p,lr,k)
            p=q
    p=best[1];H,_=rivals.states(name,p,rivals.s0(name,D.C),jnp.concatenate([X,X[-1:]]));H=H[1:];c2=[jnp.concatenate([a[1:],a[-1:]]) for a in ctx]
    return np.stack([np.minimum(np.asarray(rivals.hap(p['hd'],jnp.concatenate([H,now(jnp.full((D.n,D.C),float(np.log(1-d))),c2)],-1),now(jnp.full((D.n,D.C),float(np.log(1-d))),c2))[...,0]).T,1) for d in D.DEL],-1)
if __name__=='__main__':
    f,split,model,mode,seed,out=sys.argv[1:7];seed=int(seed);t0=time.time();D=Data(f);a,b=SP[split];use=D.ok&(D.D<a)&(D.r<-.01)&(D.N>=15)&((D.r>np.log(.9)) if mode=='calm' else True)
    if model=='mean': k=D.ok&(D.D<a)&(D.N>=15);F=np.broadcast_to(D.T[k].mean(0),D.T.shape)
    elif model.startswith('fragility'): F=np.minimum(fragility(D,tuple(model.split('-')[1:]),use,{}),1)
    elif model in('gbm','loglinear'): F=tabular(D,model,use)
    else: F=neural(D,model,use,seed)
    te=D.ok&(D.D>=a)&(D.D<b)&(D.N>=15);tab={}
    for i,d in enumerate(D.DEL):
        t,q=D.T[te][:,i],F[te][:,i];w=[spearmanr(D.T[c][te[c]][:,i],F[c][te[c]][:,i])[0] for c in range(D.C) if te[c].sum()>60 and D.T[c][te[c]][:,i].std()>1e-4 and F[c][te[c]][:,i].std()>1e-7];tab[f'{d:.2f}']=dict(n=int(te.sum()),true=float(t.mean()),pred=float(q.mean()),mae=float(np.abs(t-q).mean()),rank=float(spearmanr(t,q)[0]) if q.std()>1e-9 else 0.,within=float(np.nanmean(w)) if w else 0.,d2=float(core.d2(t,np.maximum(q,1e-6))))
    os.makedirs(out,exist_ok=True);tag=f'{out}/{model}_{mode}_{seed}';json.dump(dict(model=model,mode=mode,seed=seed,split=split,fit_days=int(use.sum()),seconds=round(time.time()-t0),table=tab),open(tag+'.json','w'),indent=1);np.savez_compressed(tag+'.npz',F=F.astype(np.float32),te=te);print(model,mode,seed,round(time.time()-t0),'s fit rows',use.sum(),'true',[round(v['true'],3) for v in tab.values()][1:7]);
    for k in('pred','mae','rank','within','d2'): print('   ',k,[round(v[k],3) for v in tab.values()][1:7])
