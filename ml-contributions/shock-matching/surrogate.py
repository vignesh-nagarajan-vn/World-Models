"""Fully learned rivals: graph networks that see the same contexts and outcomes as the hybrid models but not the rules.

    python surrogate.py DOMAIN LEVEL NOISE OUT [--seeds 5] [--n 500] [--split dev|test]
`rollout` repeats one learned message-passing step (a learned simulator); `direct` maps the context to the outcome with three rounds. Both get every
constant of the system as input: contacts, impacts, sizes. Trained with absolute error, learning rate and width chosen on validation error.
"""
import sys,json,time,argparse
import train as T
import jax,jax.numpy as jnp,numpy as np
from functools import partial
from domains import DOMAINS
def graph(D,x):
    """Node features, edge weights (scaled to order one) and global inputs."""
    n=type(D).__name__
    if n in('FireSale','Spiral'): E=(x['q'][None,:]*((x['mix']*x['kap'])@x['mix'].T))*4;return jnp.concatenate([x['z'],x['q'][:,None]*8,x['mix'],(x['mix']@x['beta'])[:,None]],-1),E,jnp.concatenate([x['kap']/2,x['beta'],x['u'][None]*5])
    if n=='Contagion': return jnp.concatenate([x['z'],x['b'][:,None]],-1),x['W']*2,jnp.array([jnp.log(x['u'])/2+2.2,x['u']*30])
    if n=='Switch': return x['z'],x['W'],jnp.array([x['u']*2,x['W'].sum(-1)[0]])
    if n=='Reservoirs': return x['z'],jnp.eye(D.N,k=-1),x['r']
lin=lambda k,a,b,s=1.:dict(W=jax.random.normal(k,(a,b))*s/a**.5,b=jnp.zeros(b));ap=lambda p,x:x@p['W']+p['b']
def init(k,D,nf,ng,h,kind):
    K=jax.random.split(k,12);R=1 if kind=='rollout' else 3
    return dict(enc=lin(K[0],nf+min(ng,8),h),glob=lin(K[1],ng,8 if ng>8 else ng),msg=[lin(K[2+i],2*h,h) for i in range(R)],up=[lin(K[5+i],2*h,h,.5) for i in range(R)],out1=lin(K[8],h+min(ng,8),h),out2=lin(K[9],h,D.T//D.every,.01))
def f(D,p,x,kind):
    v,E,g=graph(D,x);g=ap(p['glob'],g) if g.shape[0]>8 else g;N=v.shape[0];h=jnp.tanh(ap(p['enc'],jnp.concatenate([v,jnp.broadcast_to(g,(N,)+g.shape)],-1)))
    def rnd(h,i): m=jnp.einsum('ij,ijk->ik',E,jnp.tanh(ap(p['msg'][i],jnp.concatenate([jnp.broadcast_to(h[:,None],(N,N,h.shape[1])),jnp.broadcast_to(h[None],(N,N,h.shape[1]))],-1))));return h+jnp.tanh(ap(p['up'][i],jnp.concatenate([h,m],-1)))
    if kind=='rollout': h=jax.lax.scan(lambda h,_:(rnd(h,0)*.9,None),h,None,length=12)[0]
    else:
        for i in range(3): h=rnd(h,i)
    return ap(p['out2'],jnp.tanh(ap(p['out1'],jnp.concatenate([h.mean(0),g]))))
@partial(jax.jit,static_argnums=(0,3,4,5,7))
def train(D,k,data,kind,h,steps,lr,bs):
    x,o=data;n=o.shape[0];x0=jax.tree.map(lambda v:v[0],x);v,E,g=graph(D,x0);k0,k1=jax.random.split(k);p=init(k0,D,v.shape[-1],g.shape[0],h,kind);mu0,sy=o.mean(0),o.std(0)+1e-6;z=jax.tree.map(jnp.zeros_like,p)
    def s(c,i):
        p,mu,nu,k=c;k,r=jax.random.split(k);ix=jax.random.randint(r,(bs,),0,n);b=jax.tree.map(lambda v:v[ix],x);g=jax.grad(lambda p:jnp.abs(jax.vmap(lambda x:f(D,p,x,kind))(b)-(o[ix]-mu0)/sy).mean())(p);gn=T._norm(g);g=jax.tree.map(lambda v:jnp.nan_to_num(v)*jnp.minimum(1.,1./gn),g);t=i+1;l=lr*.5*(1+jnp.cos(jnp.pi*i/steps))
        mu=jax.tree.map(lambda a,b:.9*a+.1*b,mu,g);nu=jax.tree.map(lambda a,b:.999*a+.001*b*b,nu,g);return (jax.tree.map(lambda p,a,b:p*(1-l*1e-2)-l*(a/(1-.9**t))/(jnp.sqrt(b/(1-.999**t))+1e-8),p,mu,nu),mu,nu,k),None
    return jax.lax.scan(s,(p,z,z,k1),jnp.arange(steps))[0][0],mu0,sy
def cell(dom,level,noise,seeds,n,steps,split,rel=.33):
    D=DOMAINS[dom];base={'dev':0,'test':10**6}[split]+1000*list(DOMAINS).index(dom);K=lambda i:jax.random.PRNGKey(base+i);tr=[T.outcomes(D,k,n,level,noise,rel) for k in jax.random.split(K(1),seeds)];X=jax.tree.map(lambda *v:jnp.stack(v),*[t[0] for t in tr]);O=jnp.stack([t[1] for t in tr]);va=T.outcomes(D,K(2),1500,level,noise,rel);te=T.outcomes(D,K(3),3000,level,noise,rel);sc=te[2].std(0)+1e-9;R={}
    for kind in('direct','rollout'):
        best=None;t0=time.time()
        for h in(32,96):
            for lr in(1e-3,4e-3,1.6e-2):
                P,m,s=jax.vmap(lambda k,x,o:train(D,k,(x,o),kind,h,steps,lr,64))(jax.random.split(K(7),seeds),X,O);pr=lambda x:jax.vmap(lambda p,m,s:jax.vmap(lambda x:f(D,p,x,kind))(x)*s+m)(P,m,s);v=float(jnp.abs(pr(va[0])-va[1]).mean()/sc.mean())
                if best is None or v<best[0]: best=(v,h,lr,np.array((jnp.abs(pr(te[0])-te[2])/sc).mean((1,2))))
        R[kind]=dict(clean=best[3].tolist(),width=best[1],lr=best[2],seconds=time.time()-t0);print(dom,level,noise,n,kind,best[1:3],'clean',round(float(best[3].mean()),4),round(time.time()-t0),'s',flush=True)
    return R
if __name__=='__main__':
    q=argparse.ArgumentParser();[q.add_argument(a) for a in('domain','level','noise','out')];q.add_argument('--seeds',type=int,default=5);q.add_argument('--n',type=int,default=500);q.add_argument('--steps',type=int,default=2000);q.add_argument('--split',default='dev');a=q.parse_args();R=cell(a.domain,float(a.level),a.noise,a.seeds,a.n,a.steps,a.split);R['_args']=vars(a);json.dump(R,open(a.out,'w'),indent=1)
