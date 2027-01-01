"""Exact cascades again, with rivals searched over 27 settings each on fresh seeds: width, learning rate and gradient clipping. discrete.py is unchanged.

    python discrete2.py L METHOD OUT
In the first batch rivals often chose the edge of their grid and none was clipped. The exact residual still searches learning rates only.
"""
import sys,json,time
import discrete as D
import jax,jax.numpy as jnp,numpy as np
from functools import partial
W={'smoothed':(.001,.003,.01),'smoothed, shock loss':(.001,.003,.01),'straight-through':(.001,.003,.01),'evolution strategies':(.003,.01,.03)};CLIP=(.01,.1,1e9);LR=(2.5e-4,1e-3,4e-3)
@partial(jax.jit,static_argnums=(2,))
def train(k,S,m,tau,lr,clip,steps=1500,bs=64):
    k0,k1=jax.random.split(k);p=D.init(k0);z=jax.tree.map(jnp.zeros_like,p);n=S[0].shape[0]
    def f(c,i):
        p,mu,nu,k=c;k,s,r=jax.random.split(k,3);ix=jax.random.randint(s,(bs,),0,n);g=jax.tree.map(jnp.nan_to_num,jax.grad(D.loss)(p,tuple(d[ix] for d in S),m,tau,r));gn=jnp.sqrt(sum((x**2).sum() for x in jax.tree.leaves(g))+1e-24);g=jax.tree.map(lambda x:x*jnp.minimum(1.,clip/gn),g);t=i+1;l=lr*.5*(1+jnp.cos(jnp.pi*i/steps))
        mu=jax.tree.map(lambda a,b:.9*a+.1*b,mu,g);nu=jax.tree.map(lambda a,b:.999*a+.001*b*b,nu,g);return (jax.tree.map(lambda p,a,b:p-l*(a/(1-.9**t))/(jnp.sqrt(b/(1-.999**t))+1e-8),p,mu,nu),mu,nu,k),gn
    (p,*_),gn=jax.lax.scan(f,(p,z,z,k1),jnp.arange(steps));return p,gn
def cell(Lmax,m,seeds=8,n=500,noise=.01,base=9*10**6):
    K=lambda i:jax.random.PRNGKey(base+i);tr=jax.vmap(lambda k:D.data(k,n,noise,Lmax))(jax.random.split(K(1),seeds));va,te=D.data(K(2),1500,noise,Lmax),D.data(K(3),4000,noise,Lmax);best=None;V={};T=[]
    grid=[(.01,lr,1e9) for lr in LR+(1.6e-2,)] if m not in W else [(w,lr,c) for w in W[m] for lr in LR for c in CLIP]
    for g in grid:
        t=time.time();P,gn=jax.vmap(lambda k,S:train(k,S,m,*g))(jax.random.split(K(7),seeds),tr);v=float(jax.vmap(lambda p:D.evaluate(p,va))(P)[0].mean());V[str(g)]=v;T.append(time.time()-t)
        if best is None or v<best[0]: best=(v,g,P,float(np.median(np.array(gn))))
    e=[np.array(x) for x in jax.vmap(lambda p:D.evaluate(p,te))(best[2])];return dict(noisy=e[0].tolist(),clean=e[1].tolist(),behaviour=e[2].tolist(),setting=best[1],median_gradient=best[3],val=V,settings=len(grid),seconds_per_setting=float(np.median(T)),L=Lmax,method=m)
if __name__=='__main__':
    L,m,out=sys.argv[1:];r=cell(float(L),m);json.dump(r,open(out,'w'),indent=1);print(L,m,'clean',np.mean(r['clean']).round(4),'setting',r['setting'],round(r['seconds_per_setting']),'s each')
