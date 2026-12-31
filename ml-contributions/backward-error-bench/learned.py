"""Fully learned surrogates of the cascade response, given the same inputs as the hybrid model. JAX on CPU."""
import numpy as np, jax, jax.numpy as jnp
from sklearn.ensemble import HistGradientBoostingRegressor as HGB
def adam(loss,P,data,steps,bs,lr,seed,val=None):
    m=jax.tree.map(jnp.zeros_like,P);v=jax.tree.map(jnp.zeros_like,P);n=len(data[0]);rng=np.random.default_rng(seed);best=(np.inf,P)
    @jax.jit
    def step(P,m,v,t,b):
        g=jax.grad(loss)(P,b);m=jax.tree.map(lambda a,x:.9*a+.1*x,m,g);v=jax.tree.map(lambda a,x:.999*a+.001*x*x,v,g);e=lr*.5*(1+jnp.cos(jnp.pi*t/steps))
        return jax.tree.map(lambda p,a,c:p-e*(a/(1-.9**(t+1)))/(jnp.sqrt(c/(1-.999**(t+1)))+1e-8),P,m,v),m,v
    lj=jax.jit(loss)
    for t in range(steps):
        i=rng.integers(0,n,bs);P,m,v=step(P,m,v,float(t),tuple(d[i] for d in data))
        if val is not None and (t%250==249 or t==steps-1):
            q=float(lj(P,val))
            if q<best[0]: best=(q,P)
    return best[1] if val is not None else P
def init(k,s): 
    ks=jax.random.split(k,len(s)-1); return [(jax.random.normal(q,(a,b))*np.sqrt(2/a),jnp.zeros(b)) for q,a,b in zip(ks,s[:-1],s[1:])]
def mlp(P,x):
    for w,b in P[:-1]: x=jax.nn.gelu(x@w+b)
    return x@P[-1][0]+P[-1][1]
def split(n,groups,seed):
    g=np.unique(groups);r=np.random.default_rng(seed).permutation(g);va=np.isin(groups,r[:max(1,len(g)//8)]);return ~va,va
class MLP:
    """Smooth network on hand-made features."""
    def __init__(s,width=256,steps=3000,seed=0): s.w,s.steps,s.seed=width,steps,seed
    def fit(s,X,y,groups):
        s.mu,s.sd=X.mean(0),X.std(0)+1e-6;Z=((X-s.mu)/s.sd).astype('f4');y=y.astype('f4');tr,va=split(len(y),groups,s.seed);iv=np.where(va)[0][:8192]
        L=lambda P,b:jnp.abs(mlp(P,b[0])[:,0]-b[1]).mean()
        s.P=adam(L,init(jax.random.PRNGKey(s.seed),[X.shape[1],s.w,s.w,s.w,1]),(Z[tr],y[tr]),s.steps,512,2e-3,s.seed,(Z[iv],y[iv]));return s
    def predict(s,X): return np.asarray(mlp(s.P,((X-s.mu)/s.sd).astype('f4')))[:,0]
class SetNet:
    """Set encoder over positions, query = shock: phi(h_i, a_i, d) pooled by impact and count, one round of feedback, then a head."""
    def __init__(s,width=64,steps=3000,seed=0): s.w,s.steps,s.seed=width,steps,seed
    @staticmethod
    def f(P,H,A,d,X=None):
        e=jnp.stack([H,jnp.log1p(100*A),H-d[:,None],jnp.broadcast_to(d[:,None],H.shape)],-1);z=jnp.zeros((H.shape[0],P['r'][-1][0].shape[1]))
        for _ in range(2):
            q=jnp.concatenate([e,jnp.broadcast_to(z[:,None],H.shape+(z.shape[-1],))],-1);u=mlp(P['e'],q);z=mlp(P['r'],jnp.concatenate([(u*A[...,None]).sum(1),(u*(A>0)[...,None]).mean(1),d[:,None],A.sum(1,keepdims=True)]+([] if X is None else [(u*A[...,None]).sum(1)/A.sum(1)[:,None],X]),-1))
        return mlp(P['o'],jnp.concatenate([z,d[:,None]]+([] if X is None else [X]),-1))[:,0]
    def fit(s,H,A,book,d,y,X=None,groups=None):
        """X: extra features per book. groups: what validation holds out whole (months on real data, books otherwise)."""
        tr,va=split(len(y),book if groups is None else groups,s.seed);s.mu,s.sd=(None,None) if X is None else (X.mean(0),X.std(0)+1e-6);XJ=None if X is None else jnp.asarray(((X-s.mu)/s.sd).astype('f4'));nx=0 if X is None else X.shape[1];iv=np.where(va)[0];iv=iv[np.random.default_rng(0).permutation(len(iv))[:512]];H=H.astype('f4');A=A.astype('f4');k=jax.random.split(jax.random.PRNGKey(s.seed),3);w=s.w;q=16
        P={'e':init(k[0],[4+q,w,w]),'r':init(k[1],[2*w+2+(w+nx if nx else 0),w,q]),'o':init(k[2],[q+1+nx,w,1])};HJ,AJ=jnp.asarray(H),jnp.asarray(A)
        L=lambda P,b:jnp.abs(s.f(P,HJ[b[0]],AJ[b[0]],b[1],None if XJ is None else XJ[b[0]])-b[2]).mean();D=(book.astype('i4'),d.astype('f4'),y.astype('f4'))
        s.P=adam(L,P,tuple(x[tr] for x in D),s.steps,64,2e-3,s.seed,tuple(x[iv] for x in D));return s
    def predict(s,H,A,book,d,X=None):
        F=jax.jit(s.f);o=[]
        for i in range(0,len(d),2048): b=book[i:i+2048];o.append(np.asarray(F(s.P,H[b].astype('f4'),A[b].astype('f4'),d[i:i+2048].astype('f4'),None if X is None else ((X[b]-s.mu)/s.sd).astype('f4'))))
        return np.concatenate(o)
def gbm(X,y,seed=0,**k): return HGB(loss=k.pop('loss','absolute_error'),max_iter=400,learning_rate=.06,max_leaf_nodes=63,min_samples_leaf=20,random_state=seed,**k).fit(X,y)
