"""Exact cascades of finitely many agents: learn who breaks at what drop from (book, shock, total sold) alone.

    python discrete.py OUT [--seeds 5] [--split dev|test] [--methods ...]
The simulator is piecewise constant, so its derivative is zero almost everywhere. Rivals smooth it (sigmoids of width tau, tuned), smooth only the
backward pass (straight-through), or perturb thresholds (evolution strategies). Shock matching uses the closed-form inverse of Theorem 4 and never
simulates. All are scored on the exact simulator.
"""
import os,sys,json,time,argparse
os.environ.setdefault('XLA_FLAGS','--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1')
import jax,jax.numpy as jnp,numpy as np
from functools import partial
N=40;H=32;sp=jax.nn.softplus
def htrue(z): return .06+.3*jax.nn.sigmoid(1.5*z[...,0]+jnp.sin(2.5*z[...,1])+z[...,1]*z[...,2])
def init(k): a,b,c=jax.random.split(k,3);return dict(W1=jax.random.normal(a,(3,H))/3**.5,b1=jnp.zeros(H),W2=jax.random.normal(b,(H,H))/H**.5,b2=jnp.zeros(H),W3=jax.random.normal(c,(H,))*.01,b3=jnp.zeros(()))
def net(p,z): h=jnp.tanh(z@p['W1']+p['b1']);h=jnp.tanh(h@p['W2']+p['b2']);return sp(h@p['W3']+p['b3']-1.5)
def inverse(h,q,L):
    """Sorted agents: cumulative sales Q (N+1) and the shock b (N+1) at which the first k agents sell; b[0] = -inf."""
    o=jnp.argsort(h);h,q=h[o],q[o];Q=jnp.concatenate([jnp.zeros(1),jnp.cumsum(q)]);return Q,jnp.concatenate([jnp.array([-10.]),jax.lax.cummax(h-L*Q[:-1])])
def simulate(h,q,L,u): Q,b=inverse(h,q,L);return Q[jnp.searchsorted(b,u,side='right')-1]
def residual(h,q,L,u,y):
    """Exact shock residual: how far the shock is from the interval of shocks for which the model's sales match y."""
    Q,b=inverse(h,q,L);Q=jax.lax.stop_gradient(Q);k=jnp.argmin(jnp.abs(Q-y));hi=jnp.where(k<N,b[jnp.minimum(k+1,N)],10.);return jnp.maximum(b[k]-u,0)+jnp.maximum(u-hi,0)
def relaxed(h,q,L,u,tau,T=40,c=0.):
    f=lambda y,_:(jnp.sum(q*jax.nn.sigmoid((u+c+L*y-h)/tau)),None);return jax.lax.scan(f,0.,None,length=T)[0]
def data(k,n,noise,Lmax):
    a,b,c,d,e=jax.random.split(k,5);z=jax.random.normal(a,(n,N,3));q=jax.random.dirichlet(b,.7*jnp.ones(N),(n,));L=jax.random.uniform(c,(n,),minval=.02,maxval=Lmax);u=jax.random.uniform(d,(n,),minval=.03,maxval=.3)
    f=jax.vmap(lambda z,q,L,u:simulate(htrue(z),q,L,u));return z,q,L,u,f(z,q,L,u+noise*jax.random.laplace(e,(n,))),f(z,q,L,u)
def loss(p,b,m,tau,k):
    z,q,L,u,y,_=b;h=net(p,z)
    if m=='exact shock residual': return jax.vmap(residual)(h,q,L,u,y).mean()/.03
    if m=='exact simulator, autodiff': return jnp.abs(jax.vmap(simulate)(h,q,L,u)-y).mean()
    if m=='smoothed': return jnp.abs(jax.vmap(partial(relaxed,tau=tau))(h,q,L,u)-y).mean()
    if m=='smoothed, shock loss': yh,s=jax.vmap(lambda h,q,L,u:jax.jvp(lambda c:relaxed(h,q,L,u,tau,c=c),(0.,),(1.,)))(h,q,L,u);return (jnp.abs(yh-y)/jax.lax.stop_gradient(s+.1)).mean()/.03
    if m=='straight-through': r=jax.vmap(partial(relaxed,tau=tau))(h,q,L,u);x=jax.vmap(simulate)(h,q,L,u);return jnp.abs(r+jax.lax.stop_gradient(x-r)-y).mean()
    if m=='evolution strategies':
        e=jax.random.normal(k,(16,)+h.shape);f=lambda h:jnp.abs(jax.vmap(simulate)(h,q,L,u)-y);d=jax.vmap(lambda e:(f(h+tau*e)-f(h-tau*e))[:,None]*e/(2*tau))(e).mean(0);return (jax.lax.stop_gradient(d)*h).sum(-1).mean()
@partial(jax.jit,static_argnums=(2,4,6))
def train(k,D,m,tau,steps,lr,bs):
    k0,k1=jax.random.split(k);p=init(k0);z=jax.tree.map(jnp.zeros_like,p);n=D[0].shape[0]
    def f(c,i):
        p,mu,nu,k=c;k,s,r=jax.random.split(k,3);ix=jax.random.randint(s,(bs,),0,n);g=jax.grad(loss)(p,tuple(d[ix] for d in D),m,tau,r);g=jax.tree.map(jnp.nan_to_num,g);t=i+1;l=lr*.5*(1+jnp.cos(jnp.pi*i/steps))
        mu=jax.tree.map(lambda a,b:.9*a+.1*b,mu,g);nu=jax.tree.map(lambda a,b:.999*a+.001*b*b,nu,g);return (jax.tree.map(lambda p,a,b:p-l*(a/(1-.9**t))/(jnp.sqrt(b/(1-.999**t))+1e-8),p,mu,nu),mu,nu,k),None
    return jax.lax.scan(f,(p,z,z,k1),jnp.arange(steps))[0][0]
@jax.jit
def evaluate(p,D): z,q,L,u,y,y0=D;h=net(p,z);yh=jax.vmap(simulate)(h,q,L,u);return jnp.abs(yh-y).mean(),jnp.abs(yh-y0).mean(),jnp.abs(h-htrue(z)).mean()
TAUS={'smoothed':(.003,.01,.03),'smoothed, shock loss':(.003,.01,.03),'straight-through':(.003,.01,.03),'evolution strategies':(.003,.01,.03)}
METHODS=('exact shock residual','exact simulator, autodiff','smoothed','smoothed, shock loss','straight-through','evolution strategies')
def cell(Lmax,noise,methods=METHODS,seeds=5,n=500,steps=1500,split='dev',lrs=(1e-3,4e-3,1.6e-2)):
    base={'dev':50,'test':5*10**6}[split];K=lambda i:jax.random.PRNGKey(base+i);tr=jax.vmap(lambda k:data(k,n,noise,Lmax))(jax.random.split(K(1),seeds));va,te=data(K(2),1500,noise,Lmax),data(K(3),4000,noise,Lmax);R={'_outcome_sd':float(te[5].std()),'_mean_guess':float(jnp.abs(te[5]-te[5].mean()).mean())}
    for m in methods:
        best=None;t0=time.time()
        for tau in TAUS.get(m,(0.01,)):
            for lr in lrs:
                P=jax.vmap(lambda k,D:train(k,D,m,tau,steps,lr,64))(jax.random.split(K(7),seeds),tr);v=float(jax.vmap(lambda p:evaluate(p,va))(P)[0].mean())
                if best is None or v<best[0]: best=(v,tau,lr,P)
        e=[np.array(x) for x in jax.vmap(lambda p:evaluate(p,te))(best[3])];R[m]=dict(noisy=e[0].tolist(),clean=e[1].tolist(),behaviour=e[2].tolist(),tau=best[1],lr=best[2],seconds=time.time()-t0)
        print(f'L<{Lmax} noise {noise} {m:26s} tau {best[1]} lr {best[2]} clean {e[1].mean():.4f} ±{e[1].std()/seeds**.5:.4f} threshold err {e[2].mean():.4f} {time.time()-t0:.0f}s',flush=True)
    return R
if __name__=='__main__':
    q=argparse.ArgumentParser();q.add_argument('out');q.add_argument('--L',type=float,default=1.);q.add_argument('--noise',type=float,default=.01);q.add_argument('--seeds',type=int,default=5);q.add_argument('--steps',type=int,default=1500);q.add_argument('--n',type=int,default=500);q.add_argument('--split',default='dev');q.add_argument('--methods',default=';'.join(METHODS));a=q.parse_args()
    R=cell(a.L,a.noise,a.methods.split(';'),a.seeds,a.n,a.steps,a.split);R['_args']=vars(a);json.dump(R,open(a.out,'w'),indent=1)
