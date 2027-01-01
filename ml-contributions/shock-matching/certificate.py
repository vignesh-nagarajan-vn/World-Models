"""Certificates and regime shift: calibrate where it is calm, test where it is not.

    python certificate.py DOMAIN OUT [--seeds 4] [--split dev|test] [--n 1000] [--steps 1500]
Everything is trained and calibrated at the domain's first (calmest) level and scored at all three. 90% intervals:
  shock   the shock residual |v| of held-out outcomes gives a radius r; the interval is what the simulator returns for shocks within r
  scaled  outcome error divided by the sensitivity s, the usual locally weighted interval
  output  outcome error, a constant width
  learned outcome error of a fully learned graph network trained on the same data
"""
import os,sys,json,time,argparse
import train as T,surrogate as G
import jax,jax.numpy as jnp,numpy as np
from functools import partial
from domains import DOMAINS,roll
@partial(jax.jit,static_argnums=0)
def explain(D,p,x,o):
    """Exact shock residual: the shift at which the model reaches each outcome, by bisection on its monotone response."""
    B=T.behave(D,p,x);span=12*D.su
    def one(B,x,o):
        def f(j,o): return jax.lax.scan(lambda c,_:((lambda m:(lambda up:(jnp.where(up,c[0],m),jnp.where(up,m,c[1])))(roll(D,B,x,m)[j]>=o))((c[0]+c[1])/2),None),(-span,span),None,length=14)[0]
        a,b=jax.vmap(f)(jnp.arange(o.shape[0]),o);return (a+b)/2
    return jax.vmap(one)(B,x,o)
@partial(jax.jit,static_argnums=0)
def at(D,p,x,c): B=T.behave(D,p,x);return jax.vmap(lambda B,x:jax.vmap(lambda j,c:roll(D,B,x,c)[j])(jnp.arange(c.shape[0]),c))(B,x)
@partial(jax.jit,static_argnums=0)
def pred(D,p,x): B=T.behave(D,p,x);return jax.vmap(lambda B,x:jax.jvp(lambda c:roll(D,B,x,c),(0.,),(1.,)))(B,x)
def q90(s): n=len(s);return np.sort(s,0)[min(n-1,int(np.ceil(.9*(n+1)))-1)]
def run(dom,seeds,n,steps,split,rel,lrs=T.LRS):
    D=DOMAINS[dom];base={'dev':0,'test':10**6}[split]+1000*list(DOMAINS).index(dom)+500;K=lambda i:jax.random.PRNGKey(base+i);l0=D.levels[0];R={str(l):{} for l in D.levels};out=lambda i,m,l:T.outcomes(D,K(i),m,l,'shift',rel)
    tr=[T.outcomes(D,k,n,l0,'shift',rel) for k in jax.random.split(K(1),seeds)];X=jax.tree.map(lambda *v:jnp.stack(v),*[t[0] for t in tr]);O=jnp.stack([t[1] for t in tr]);va,ca=out(2,1000,l0),out(3,1000,l0);te={l:out(10+i,2000,l) for i,l in enumerate(D.levels)};ks=jax.random.split(K(7),seeds)
    b=None
    for lr in lrs:
        P,_=jax.vmap(lambda k,x,o:T.train(D,k,(x,o),'shock',steps,lr,64))(ks,X,O);v=float(jax.vmap(lambda p:T.evaluate(D,p,*va))(P)['noisy'].mean())
        if b is None or v<b[0]: b=(v,P)
    P=b[1];b=None
    for h in(48,):
        for lr in(1e-3,4e-3,1.6e-2):
            Q=jax.vmap(lambda k,x,o:G.train(D,k,(x,o),'direct',h,steps,lr,64))(ks,X,O);v=float(jnp.mean(jnp.array([jnp.abs(jax.vmap(lambda x:G.f(D,jax.tree.map(lambda a:a[i],Q[0]),x,'direct'))(va[0])*Q[2][i]+Q[1][i]-va[1]).mean() for i in range(seeds)])))
            if b is None or v<b[0]: b=(v,Q)
    Q=b[1];sur=jax.jit(lambda i,x:jax.vmap(lambda x:G.f(D,jax.tree.map(lambda a:a[i],Q[0]),x,'direct'))(x)*Q[2][i]+Q[1][i])
    for i in range(seeds):
        p=jax.tree.map(lambda a:a[i],P);y,s=map(np.array,pred(D,p,ca[0]));o=np.array(ca[1]);v=np.abs(np.array(explain(D,p,ca[0],ca[1])));r=q90(v);qs,qo,ql=q90(np.abs(y-o)/(s+1e-6)),q90(np.abs(y-o)),q90(np.abs(np.array(sur(i,ca[0]))-o))
        for l,(x,o,y0) in te.items():
            o,y0=np.array(o),np.array(y0);y,s=map(np.array,pred(D,p,x));w=np.array(sur(i,x));st=np.array(jax.vmap(lambda B,x:jax.jvp(lambda c:roll(D,B,x,c),(0.,),(1.,))[1])(D.behave_true(D.inputs(x)),x));hot=st>=np.quantile(st,.9,axis=0)
            I=dict(shock=(np.array(at(D,p,x,jnp.array(-r,jnp.float32))),np.array(at(D,p,x,jnp.array(r,jnp.float32)))),scaled=(y-qs*(s+1e-6),y+qs*(s+1e-6)),output=(y-qo,y+qo),learned=(w-ql,w+ql));sd=y0.std(0);e=R[str(l)]
            e.setdefault('error_hybrid',[]).append(float((np.abs(y-y0)/sd).mean()));e.setdefault('error_learned',[]).append(float((np.abs(w-y0)/sd).mean()))
            for m,(a,b_) in I.items(): k=(o>=a-1e-6)&(o<=b_+1e-6);e.setdefault(m,[]).append(dict(coverage=float(k.mean()),hot=float(k[hot].mean()),width=float(((b_-a)/sd).mean()),median_width=float(np.median((b_-a)/sd))))
            wd=((I['shock'][1]-I['shock'][0])/sd).ravel();er=(np.abs(y-y0)/sd).ravel();o_=np.argsort(wd);e.setdefault('error_by_width',[]).append([float(z.mean()) for z in np.array_split(er[o_],10)]);e.setdefault('width_deciles',[]).append([float(z.mean()) for z in np.array_split(wd[o_],10)])
    return R
if __name__=='__main__':
    q=argparse.ArgumentParser();q.add_argument('domain');q.add_argument('out');q.add_argument('--seeds',type=int,default=4);q.add_argument('--n',type=int,default=1000);q.add_argument('--steps',type=int,default=1500);q.add_argument('--split',default='dev');q.add_argument('--rel',type=float,default=.33);a=q.parse_args();t=time.time()
    R=run(a.domain,a.seeds,a.n,a.steps,a.split,a.rel);R['_args']=vars(a);R['seconds']=time.time()-t;json.dump(R,open(a.out,'w'),indent=1)
    for l,e in R.items():
        if isinstance(e,dict) and 'shock' in e: print(a.domain,l,'error hybrid %.3f learned %.3f |'%(np.mean(e['error_hybrid']),np.mean(e['error_learned'])),' '.join('%s cov %.3f hot %.3f width %.2f;'%(m,*[np.mean([z[k] for z in e[m]]) for k in('coverage','hot','width')]) for m in('shock','scaled','output','learned')),flush=True)
    print(round(R['seconds']),'s')
