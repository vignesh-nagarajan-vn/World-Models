"""Fragility memory: a recurrent layer whose hidden state is a conserved population of latent agents spread over distance to failure.

State M[c, side, j] >= 0, sum_j M = 1: the share of the open total held by agents that fail once the driving signal has moved distance (j+1/2)W
against them (side 0: falls, side 1: rises). One step, given the signal's low, high and close and the change of the total:
    read     agents the signal crossed fail with probability pi(speed): out = pi * sum_j M_j * crossed_j
    erase    exactly the mass that failed leaves the state                              (ablations: noerase, eraseall)
    correct  what failed, against what should have, rescales the crowd near the level reached                  (ablation: noassim)
    decay    survivors leave quietly at a learned rate that depends on distance         (ablation: flat = one rate)
    move     the signal's close shifts every distance exactly                           (no parameters)
    write    new mass = whatever the observed total needs, placed by a learned kernel   (conservation)
    Ablation `fresh`: the population is redrawn from the kernel at every step, so nothing about past entries is remembered.
pi has one scale per side and series and one speed exponent (`rush`): a fast crossing leaves less time to step aside. Past failures
    correct it through a discounted Gamma-Poisson posterior (prior strength and discount learned; ablation: noadapt).
Where the rules make failure certain (on-chain liquidation), pi = 1 (`certain`).
Nothing else is learned.
"""
from dataclasses import dataclass,field
from functools import partial
import numpy as np,jax,jax.numpy as jnp
sp=jax.nn.softplus
@dataclass(frozen=True)
class Cfg:
    W:float=.005;G:int=160;KN:int=14;dmin:float=.004;dmax:float=.8;nx:int=0;ne:int=2;h0:float=-7.;hv0:float=-2.5;m0:float=-3.;y0:float=1e-3;a0:float=-4.;l0:float=-2.;flags:tuple=('rush',)
    def knots(s): return np.geomspace(s.dmin,s.dmax,s.KN)
    def bins(s): return (np.arange(s.G)+.5)*s.W
    def basis(s):
        x=np.log(s.bins());k=np.log(s.knots());i=np.clip(np.searchsorted(k,x)-1,0,s.KN-2);f=np.clip((x-k[i])/(k[i+1]-k[i]),0,1);A=np.zeros((s.G,s.KN));A[np.arange(s.G),i]=1-f;A[np.arange(s.G),i+1]+=f;return jnp.array(A,jnp.float32)
def init(cfg,C):
    z=lambda v:jnp.full((2,cfg.KN),v);rng=np.random.default_rng(0);a=np.linspace(-1,1,cfg.KN);ke=np.stack([a,a*a-.4]+[rng.normal(0,.3,cfg.KN)]*8)[:max(cfg.ne,1)]
    return dict(e=jnp.zeros((C,max(cfg.ne,1))),ke=jnp.array(ke,jnp.float32),k=z(0.),kx=jnp.zeros((max(cfg.nx,1),cfg.KN)),h=z(cfg.h0),hv=z(cfg.hv0),m=jnp.full(2,cfg.m0),c=jnp.zeros((C,2)),rp=jnp.zeros(2),ga=jnp.array([0.,0.]),gl=jnp.array([-7.,-7.]),**{'as':jnp.full(2,cfg.a0),'al':jnp.full(2,cfg.l0)})
def kernel(p,cfg,x=None):
    A=cfg.basis();k=p['k']@A.T
    if 'heatmap' in cfg.flags: # the industry picture: fixed leverage 5x to 100x, no learning
        q=np.zeros(cfg.G)
        for L in(5,10,25,50,100): q[min(int(-np.log(1-1/L+.005)/cfg.W),cfg.G-1)]+=.2
        k=jnp.log(jnp.array(q)+1e-6)[None]+0*k
    k=k[None]+(jnp.einsum('ce,eg->cg',p['e'],p['ke']@A.T)[:,None] if cfg.ne and 'heatmap' not in cfg.flags else 0*p['e'][:,:1,None])   # markets differ by a small embedding
    return jax.nn.softmax(k+(0. if x is None or cfg.nx==0 else jnp.einsum('cx,xg->cg',x,p['kx']@A.T)[:,None]),-1)
def start(p,cfg,C): return jnp.broadcast_to(kernel(p,cfg),(C,2,cfg.G)),jnp.zeros((C,2,2))
def crossed(cfg,b0,lo,hi):
    J=jnp.arange(cfg.G);return jnp.stack([jnp.clip((b0[:,None]-J+1)-lo[:,None],0,1),jnp.clip(hi[:,None]-(b0[:,None]+J),0,1)],1)
def cell(p,cfg):
    W,G=cfg.W,cfg.G;A=cfg.basis();hz=sp(p['h']@A.T);hv=sp(p['hv']@A.T);J=jnp.arange(G);F=cfg.flags
    if 'flat' in F: hz=hz[:,-1:]*jnp.ones_like(hz);hv=hv[:,-1:]*jnp.ones_like(hv)
    if 'heatmap' in F: hz=0*hz;hv=0*hv
    al=sp(p['ga'])*cfg.y0;dl=sp(p['gl'])
    def f(S,z):  # z: ok, previous close, close, low, high (all in units of W), total ratio old/new, turnover, elapsed time, context, observed failures
        M,g=S;ok,u0,u,lo,hi,rat,turn,n,x,y=z;b0=jnp.floor(u0);b=jnp.floor(u);hit=M*crossed(cfg,b0,lo,hi);pi=scale(p)*((al+g[...,0])/(al+g[...,1]) if 'noadapt' not in F else 1.)   # Gamma-Poisson posterior of the failure rate, past only
        if 'rush' in F: s=jnp.stack([b0+.5-lo,hi-b0-.5],1)*W;pi=pi*(jnp.clip(s,1e-5)/jnp.sqrt(jnp.maximum(n,1.))[:,None]/.01)**sp(p['rp'])
        pi=jnp.ones_like(pi) if 'certain' in F else pi/(1+pi**4)**.25;out=pi*hit.sum(-1)                       # a crossed agent fails with probability pi <= 1
        if 'noerase' not in F: M=M-(hit if 'eraseall' in F else pi[...,None]*hit)   # exactly what failed leaves
        if 'noassim' not in F:                                                          # correct the crowd: what failed, against what should have, tells who is next
            q=jnp.exp(p['as']);f=(q[:2]+y)/(q[:2]+out);J1=(J+.5)[None,None]*W;reach=jnp.stack([b0+.5-lo,hi-b0-.5],1)[...,None]*W;near=jnp.exp(-jnp.clip(J1-reach,0)/jnp.exp(p['al'])[:,None])
            M=M*jnp.where(ok[:,None],f,1.)[...,None]**(near*(hit.sum(-1)>0)[...,None])
        M=M*jnp.exp(-(hz[None]*n[:,None,None]+hv[None]*turn[:,None,None]))*rat[:,None,None];d=(b-b0).astype(jnp.int32);i=jnp.stack([J[None]-d[:,None],J[None]+d[:,None]],1)
        M=jnp.where((i>=0)&(i<G),jnp.take_along_axis(M,jnp.clip(i,0,G-1),-1),0.);s=M.sum(-1,keepdims=True);
        if 'fresh' in F: M=0*M;s=0*s                                               # ablation: forget everyone, redraw the whole crowd every step
        M=jnp.where(s<1,M+(1-s)*kernel(p,cfg,x),M/jnp.maximum(s,1e-9));o=ok[:,None,None]
        g=jnp.where(o,jnp.exp(-dl*n[:,None])[...,None]*(g+jnp.stack([y,out],-1)),g)
        return (jnp.where(o,M,kernel(p,cfg)),g),jnp.where(ok[:,None],out,0.)
    return f
def run(p,cfg,M,Z): return jax.lax.scan(cell(p,cfg),M,Z)
def scale(p): return jnp.exp(p['m']+p['c'])
def adam(loss,b2=.98,clip=20.):
    tm=jax.tree.map
    @jax.jit
    def upd(p,m,u,k,lr,*a):
        (l,aux),g=jax.value_and_grad(loss,has_aux=True)(p,*a);gn=jnp.sqrt(sum((x**2).sum() for x in jax.tree.leaves(g)));g=tm(lambda a:a*jnp.minimum(1,clip/(gn+1e-9)),g);m=tm(lambda m,g:.9*m+.1*g,m,g);u=tm(lambda u,g:b2*u+(1-b2)*g*g,u,g)
        return tm(lambda p,m,u:p-lr*(m/(1-.9**k))/(jnp.sqrt(u/(1-b2**k))+1e-8),p,m,u),m,u,l,aux
    return upd
def rough(p): return sum((jnp.diff(p[k],axis=-1)**2).sum() for k in('k','kx','h','hv'))
def poisson(r,y): return r-y*jnp.log(jnp.clip(r,1e-9))
def d2(y,r):
    dev=lambda y,p:2*(y*np.log(np.maximum(y,1e-12)/np.maximum(p,1e-9))-(y-p)).sum();return 1-dev(y,r)/dev(y,np.full(len(y),y.mean()))
