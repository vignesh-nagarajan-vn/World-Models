"""Real epidemics: weekly COVID-19 cases in US states and large counties (JHU CSSE, CC BY 4.0), forecast up to eight weeks ahead.

    python epidemic.py CSV OUT [--level state|county] [--split dev|test]
Known: the renewal equation. Next week's cases are a transmission rate times a fixed mix of the last three weeks. Unknown: the rate, a network of what is
visible at the forecast date and the lead. The shock is a shift of log transmission in every week (`shock`) or extra imported cases (`shock_import`). Models are refitted every 13 weeks on the past only.
"""
import os,sys,json,time,argparse
os.environ.setdefault('XLA_FLAGS','--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1')
import jax,jax.numpy as jnp,numpy as np,pandas as pd
from functools import partial
from losses import LOSS,_norm
HOR=8;LAG=8;H=32;MIX=jnp.array([.62,.28,.10]);FL=1.
def load(csv,level,top=300):
    d=pd.read_csv(csv);dc=[c for c in d.columns if c[0].isdigit() and '/' in c];d=d[(d.FIPS<57000)&(d.FIPS>0)] if level=='county' else d[d.UID>=84000000]
    d=d.groupby('Province_State')[dc].sum() if level=='state' else d.set_index('Combined_Key')[dc];pop=None
    X=d.to_numpy(float);wk=np.arange(6,X.shape[1],7);W=np.diff(np.concatenate([np.zeros((len(X),1)),np.maximum.accumulate(X,1)[:,wk]],1),axis=1);dates=pd.to_datetime([dc[i] for i in wk],format='%m/%d/%y')
    k=np.argsort(-X[:,-1])[:top if level=='county' else 51];S=X[k,-1:];return W[k]/S*3000.,[str(x.date()) for x in dates],list(d.index[k])        # cases per 3000 eventually reported: a population proxy, a constant per place
def build(W,dates):
    """One row per place and origin week: the last LAG weeks, inputs known at the origin, and the next HOR weeks."""
    n,T=W.shape;P=[];l=np.log(W+FL)
    doy=np.array([pd.Timestamp(x).dayofyear for x in dates])/365.25*2*np.pi;nat=np.log(W.mean(0)+FL)
    for t in range(LAG-1,T):
        h=l[:,t-LAG+1:t+1];cum=W[:,:t+1].sum(1)/3000;f=np.column_stack([np.diff(h,axis=1),h[:,-1]/5-.5,(h[:,-1]-h.mean(1)),cum,np.full((n,2),[np.sin(doy[t]),np.cos(doy[t])]),np.full((n,3),[nat[t]-nat[t-1],nat[t-1]-nat[t-2],nat[t]-nat[t-3]])])
        P.append((np.full(n,t),f,W[:,t-2:t+1][:,::-1],W[:,t+1:t+1+HOR] if t+HOR<T else np.full((n,HOR),np.nan)))
    return [np.concatenate(x) for x in zip(*P)]
def init(k,d): a,b,c=jax.random.split(k,3);return dict(W1=jax.random.normal(a,(d+1,H))/d**.5,b1=jnp.zeros(H),W2=jax.random.normal(b,(H,H))/H**.5,b2=jnp.zeros(H),W3=jax.random.normal(c,(H,))*.01,b3=jnp.zeros(()))
def rate(p,f): x=jnp.concatenate([jnp.broadcast_to(f,(HOR,f.shape[0])),(jnp.arange(HOR)[:,None]-3.5)/4],1);h=jnp.tanh(x@p['W1']+p['b1']);h=jnp.tanh(h@p['W2']+p['b2']);return jnp.exp(2*jnp.tanh(.5*(h@p['W3']+p['b3'])))
def roll(p,f,x0,c,d=0.): return jax.lax.scan(lambda x,r:(lambda y:(jnp.concatenate([y[None],x[:-1]]),y))(r*jnp.exp(d)*(MIX@x)+c),x0,rate(p,f))[1]
@partial(jax.jit,static_argnums=(2,3,5))
def train(k,D,m,steps,lr,bs):
    f,x0,o=D;k0,k1=jax.random.split(k);st=(init(k0,f.shape[1]),jnp.zeros(()));z=jax.tree.map(jnp.zeros_like,st);imp=m!='shock';a=dict(sy=jnp.abs(o-jnp.median(o)).mean(),su=FL*5 if imp else .1,eps=FL);m=m.replace('_import','')
    def L(st,ix):
        y,s=jax.vmap(lambda f,x0:jax.jvp(lambda c:roll(st[0],f,x0,c if imp else 0.,0. if imp else c),(0.,),(1.,)))(f[ix],x0[ix]);return LOSS[m](y,s,o[ix],dict(a,ls=st[1])).mean()
    def g(c,i):
        st,mu,nu,k=c;k,s=jax.random.split(k);d=jax.grad(L)(st,jax.random.randint(s,(bs,),0,f.shape[0]));n=_norm(d);d=jax.tree.map(lambda v:jnp.where(jnp.isfinite(n),v,0.)*(jnp.minimum(1.,1./n) if m.endswith('_clip') else 1.),d)
        mu=jax.tree.map(lambda a,b:.9*a+.1*b,mu,d);nu=jax.tree.map(lambda a,b:.999*a+.001*b*b,nu,d);t=i+1;l=lr*.5*(1+jnp.cos(jnp.pi*i/steps));return (jax.tree.map(lambda p,a,b:p-l*(a/(1-.9**t))/(jnp.sqrt(b/(1-.999**t))+1e-8),st,mu,nu),mu,nu,k),n
    (st,*_),n=jax.lax.scan(g,(st,z,z,k1),jnp.arange(steps));return st[0],n
pred=jax.jit(lambda P,f,x0:jnp.median(jax.vmap(lambda p:jax.vmap(lambda f,x:roll(p,f,x,0.))(f,x0))(P),0))
LRS=(1e-3,4e-3,1.6e-2)
def run(csv,level,split,methods,seeds=5,steps=1500):
    W,dates,names=load(csv,level);t,f,x0,o=build(W,dates);lo,hi={'dev':('2020-12-01','2021-06-30'),'test':('2021-07-01','2023-01-08')}[split];ds=np.array(dates);ok=np.isfinite(o).all(1);R={m:[] for m in methods};out={'n_places':len(names),'level':level,'split':split};Q=[i for i,d in enumerate(dates) if lo<=d<=hi]
    blocks=[Q[i:i+13] for i in range(0,len(Q),13)];spikes={m:[] for m in methods};lrs={m:[] for m in methods}
    for b in blocks:
        a=b[0];tr=ok&(t+HOR<=a-1-13)&(t>=12);va=ok&(t+HOR<=a-1)&(t>a-1-13-HOR)&(t>=12);mu,sd=f[tr].mean(0),f[tr].std(0)+1e-6;F=np.clip((f-mu)/sd,-5,5);full=ok&(t+HOR<=a-1)&(t>=12);te=np.isin(t,b)&ok
        G=lambda s:tuple(jnp.array(v[s],jnp.float32) for v in(F,x0,o))
        for m in methods:
            best=None
            for lr in LRS:                                             # chosen on the last quarter before the block, in log error: neutral between losses
                P,_=jax.vmap(lambda k:train(k,G(tr),m,steps//2,lr,256))(jax.random.split(jax.random.PRNGKey(a),3));y=np.array(pred(P,*G(va)[:2]));e=abs(np.log(y+FL)-np.log(o[va]+FL)).mean()
                if best is None or e<best[0]: best=(e,lr)
            P,n=jax.vmap(lambda k:train(k,G(full),m,steps,best[1],256))(jax.random.split(jax.random.PRNGKey(a+1),seeds));R[m].append(np.array(pred(P,*G(te)[:2])));n=np.array(n);spikes[m].append(float(np.nanmax(n)/np.nanmedian(n)));lrs[m].append(best[1])
        R.setdefault('_o',[]).append(o[te]);R.setdefault('_t',[]).append(t[te]);R.setdefault('_p',[]).append(np.repeat(x0[te][:,:1],HOR,1));print(dates[a],int(tr.sum()),{m:round(float(abs(R[m][-1]-o[te]).mean()/abs(R['_p'][-1]-o[te]).mean()),3) for m in methods},flush=True)
    O,T_,Pz=(np.concatenate(R.pop(k)) for k in('_o','_t','_p'));M={m:np.concatenate(v) for m,v in R.items()};M['persistence']=Pz;wk=np.unique(T_)
    for m,y in M.items():
        ae,le=abs(y-O),abs(np.log(np.maximum(y,0)+FL)-np.log(O+FL));out[m]=dict(mae=ae.mean(0).tolist(),log=le.mean(0).tolist(),mae_week=[float(ae[T_==w].mean()) for w in wk],log_week=[float(le[T_==w].mean()) for w in wk],spike=spikes.get(m),lr=lrs.get(m))
    out['weeks']=[dates[w] for w in wk];return out
if __name__=='__main__':
    q=argparse.ArgumentParser();q.add_argument('csv');q.add_argument('out');q.add_argument('--level',default='state');q.add_argument('--split',default='dev');q.add_argument('--methods',default='shock,mae,mae_clip,mse_clip,log,laplace');q.add_argument('--seeds',type=int,default=5);q.add_argument('--steps',type=int,default=1500);a=q.parse_args();t0=time.time()
    r=run(a.csv,a.level,a.split,a.methods.split(','),a.seeds,a.steps);json.dump(r,open(a.out,'w'),indent=1)
    for m,v in r.items():
        if isinstance(v,dict): print(f"{m:12s} MAE {np.mean(v['mae']):.3f}  by lead {np.round(v['mae'],2)}  log {np.mean(v['log']):.3f}  spike {np.round(v['spike'] or 0)}")
    print(round(time.time()-t0),'s')
