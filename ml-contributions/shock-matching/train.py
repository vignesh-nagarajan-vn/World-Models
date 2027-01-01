"""Train the unknown behaviour of a domain from outcomes, under any loss in losses.py, with several seeds at once.

    python train.py DOMAIN LEVEL NOISE METHODS OUT [--seeds 10] [--n 500] [--steps 1500] [--split dev|test]
NOISE: shift (one Laplace error per trajectory in the shock), indep (one per step), output (added to outcomes, proportional to their spread).
Learning rates are chosen per method on validation error in outcome units, which is what the ordinary losses minimise and shock matching does not.
"""
import os,sys,json,time,argparse
os.environ.setdefault('XLA_FLAGS','--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1')
import jax,jax.flatten_util,jax.numpy as jnp,numpy as np
from functools import partial
from domains import DOMAINS,roll,majorant
from losses import LOSS,_norm,sg
H=32;LRS=(1e-3,4e-3,1.6e-2,6.4e-2)
def init(k,D):
    a,b,c=jax.random.split(k,3);return dict(W1=jax.random.normal(a,(D.zdim,H))/D.zdim**.5,b1=jnp.zeros(H),W2=jax.random.normal(b,(H,H))/H**.5,b2=jnp.zeros(H),W3=jax.random.normal(c,(H,D.odim))*.01,b3=jnp.zeros(D.odim))
def behave(D,p,x): h=jnp.tanh(D.inputs(x)@p['W1']+p['b1']);h=jnp.tanh(h@p['W2']+p['b2']);return D.behave_net(h@p['W3']+p['b3'])
def outcomes(D,k,n,level,noise,rel):
    """Contexts, noisy outcomes, and the outcomes without noise."""
    a,b,c=jax.random.split(k,3);x=D.sample(a,n,level);B=D.behave_true(D.inputs(x));y0=jax.vmap(lambda B,x:roll(D,B,x))(B,x);s=rel*D.su
    if noise=='shift': y=jax.vmap(lambda B,x,e:roll(D,B,x,e))(B,x,s*jax.random.laplace(b,(n,)))
    elif noise=='indep': y=jax.vmap(lambda B,x,e:roll(D,B,x,0.,e))(B,x,s*jax.random.laplace(b,(n,D.T)))
    elif noise=='output': y=y0+rel*.3*y0.std(0)*jax.random.laplace(b,y0.shape)
    else: y=y0
    return x,y,y0
def batch_loss(D,st,b,m,a):
    p,ls=st;x,o=b;m=m.removesuffix('_clip')
    f=lambda p,x,c:roll(D,behave(D,p,x),x,c,trunc=5 if m=='trunc' else 0);aux=dict(a,ls=ls)
    if m in('shock','shock_l2','laplace'): y,s=jax.vmap(lambda x:jax.jvp(lambda c:f(p,x,c),(0.,),(1.,)))(x)
    else: y=jax.vmap(lambda x:f(p,x,0.))(x);s=None
    if m=='shock_maj': aux['m']=jax.vmap(lambda x:majorant(D,behave(D,p,x),x))(x)
    if m=='gauss_ind': aux['p']=jax.vmap(lambda x:jnp.sqrt((jax.jacrev(lambda e:roll(D,behave(D,p,x),x,0.,e))(jnp.zeros(D.T))**2).sum(-1)+1e-18))(x)
    if m=='pernorm': aux['g']=jax.vmap(lambda x:(lambda J:jnp.sqrt(sum((v.reshape(v.shape[0],-1)**2).sum(-1) for v in jax.tree.leaves(J))+1e-18))(jax.jacrev(lambda p:f(p,x,0.))(p)))(x)
    return jnp.nan_to_num(LOSS['mae' if m=='trunc' else m](y,s,o,aux),nan=0.,posinf=0.).mean()
def hig(D,st,b,a,cut=1e-3):
    """Half-inverse gradients (Schnell et al., ICLR 2022): the step uses the batch Jacobian to the power -1/2."""
    p,ls=st;x,o=b;flat,un=jax.flatten_util.ravel_pytree(p);f=lambda q:(jax.vmap(lambda x:roll(D,behave(D,un(q),x),x))(x)/a['sy']).ravel()
    r=f(flat)-(o/a['sy']).ravel();J=jax.jacrev(f)(flat);U,S,V=jnp.linalg.svd(J,full_matrices=False);w=jnp.where(S>cut*S[0],S**-.5,0.);return un(V.T@(w*(U.T@r))),jnp.zeros_like(ls)
@partial(jax.jit,static_argnums=(0,3,4,6))
def train(D,k,data,m,steps,lr,bs):
    x,o=data;n=o.shape[0];a=dict(sy=o.std(0)+1e-6,su=D.su,eps=D.eps);k0,k1=jax.random.split(k);st=(init(k0,D),jnp.log(jnp.array(.3*D.su)));z=jax.tree.map(jnp.zeros_like,st)
    def f(c,i):
        st,mu,nu,k=c;k,s=jax.random.split(k);ix=jax.random.randint(s,(bs,),0,n);b=(jax.tree.map(lambda v:v[ix],x),o[ix]);l=lr*.5*(1+jnp.cos(jnp.pi*i/steps))
        g=hig(D,st,b,a) if m=='hig' else jax.grad(lambda st:batch_loss(D,st,b,m,a))(st);gn=_norm(g);ok=jnp.isfinite(gn);g=jax.tree.map(lambda v:jnp.where(ok,v,0.),g)
        if m.endswith('_clip'): g=jax.tree.map(lambda v:v*jnp.minimum(1.,1./gn),g)
        if m=='hig': return (jax.tree.map(lambda p,g:p-l*g,st,g),mu,nu,k),gn
        mu=jax.tree.map(lambda a,b:.9*a+.1*b,mu,g);nu=jax.tree.map(lambda a,b:.999*a+.001*b*b,nu,g);t=i+1
        return (jax.tree.map(lambda p,a,b:p-l*(a/(1-.9**t))/(jnp.sqrt(b/(1-.999**t))+1e-8),st,mu,nu),mu,nu,k),gn
    (st,*_),gn=jax.lax.scan(f,(st,z,z,k1),jnp.arange(steps));return st[0],gn
@partial(jax.jit,static_argnums=0)
def evaluate(D,p,x,y,y0):
    B=behave(D,p,x);yh,s=jax.vmap(lambda B,x:jax.jvp(lambda c:roll(D,B,x,c),(0.,),(1.,)))(B,x);sc=y0.std(0)+1e-9;Bt=D.behave_true(D.inputs(x))
    return dict(noisy=(jnp.abs(yh-y)/sc).mean(),clean=(jnp.abs(yh-y0)/sc).mean(),shock=(jnp.minimum(jnp.abs(yh-y0)/(jnp.abs(s)+1e-9),10*D.su)/D.su).mean(),behaviour=(jnp.abs(B-Bt)/Bt.std((0,1))).mean())
def cell(dom,level,noise,methods,seeds=10,n=500,steps=1500,split='dev',rel=.33,lrs=LRS,verbose=True):
    D=DOMAINS[dom];base={'dev':0,'test':10**6}[split]+1000*list(DOMAINS).index(dom);K=lambda i:jax.random.PRNGKey(base+i);tr=[outcomes(D,k,n,level,noise,rel) for k in jax.random.split(K(1),seeds)]
    X=jax.tree.map(lambda *v:jnp.stack(v),*[t[0] for t in tr]);O=jnp.stack([t[1] for t in tr]);va=outcomes(D,K(2),1500,level,noise,rel);te=outcomes(D,K(3),3000,level,noise,rel);R={}
    _,s=jax.vmap(lambda B,x:jax.jvp(lambda c:roll(D,B,x,c),(0.,),(1.,)))(D.behave_true(D.inputs(te[0])),te[0]);s=np.abs(np.array(s)).ravel();R['_amplification']=[float(v) for v in np.quantile(s,[.1,.5,.9,.99])]
    for m in methods:
        t0=time.time();best=None;ks=jax.random.split(K(7),seeds);log={}
        for lr in lrs:
            P,gn=jax.vmap(lambda k,x,o:train(D,k,(x,o),m,steps,lr*(10 if m=='hig' else 1),64))(ks,X,O);v=jax.vmap(lambda p:evaluate(D,p,*va))(P);u=np.nan_to_num(np.array(v['noisy']),nan=1e3);log[lr]=float(u.mean())
            if best is None or u.mean()<best[0]: best=(u.mean(),lr,P,gn)
        e={k:np.array(v).tolist() for k,v in jax.vmap(lambda p:evaluate(D,p,*te))(best[2]).items()};g=np.array(best[3]);R[m]=dict(e,lr=best[1],val=log,spike=float(np.nanmax(g)/np.nanmedian(g)),seconds=time.time()-t0)
        if verbose: print(f"{dom} {level} {noise} {m:10s} lr {best[1]:.3f} clean {np.mean(e['clean']):.4f} ±{np.std(e['clean'])/seeds**.5:.4f} noisy {np.mean(e['noisy']):.4f} behav {np.mean(e['behaviour']):.3f} spike {R[m]['spike']:.0f} {R[m]['seconds']:.0f}s",flush=True)
    return R
if __name__=='__main__':
    q=argparse.ArgumentParser();[q.add_argument(a) for a in('domain','level','noise','methods','out')];q.add_argument('--seeds',type=int,default=10);q.add_argument('--n',type=int,default=500);q.add_argument('--steps',type=int,default=1500);q.add_argument('--split',default='dev');q.add_argument('--rel',type=float,default=.33);a=q.parse_args()
    R=cell(a.domain,float(a.level),a.noise,a.methods.split(','),a.seeds,a.n,a.steps,a.split,a.rel);R['_args']=vars(a);json.dump(R,open(a.out,'w'),indent=1)
