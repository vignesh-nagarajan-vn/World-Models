"""Month-ahead cascades on real MakerDAO and Liquity v1 books: borrowers trained through the exact cascade by shock matching.

    python onchain.py BOOKS OUT --protocol maker|liquity --L 1 --split dev|test [--methods ...]
Known: the liquidation rule and the price impact. Unknown: how each position's distance to liquidation and size change in 28 days. A network gives both,
starting from "nobody acts". Training sees outcomes only: the cascade of the real later book at each of 50 shocks. Books and scores follow
../backward-error-bench. Its 2022 to 2024 test weeks were already used there, so here they are development data; the test is 2025 and 2026.
"""
import os,sys,json,time,argparse
os.environ.setdefault('XLA_FLAGS','--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1')
import jax,jax.numpy as jnp,numpy as np,pandas as pd
from functools import partial
HERE=os.path.dirname(os.path.abspath(__file__));BE=HERE+'/../backward-error-bench';sys.path.insert(0,BE)
import real
from core import Map
H=32;NP=1200;NE=200;GRID=real.GRID;G=jnp.array(GRID,jnp.float32)
SPLIT={'dev':dict(train='2022-12-31',val='2023-09-30',lo='2023-10-01',hi='2024-12-02'),'test':dict(train='2023-12-31',val='2024-12-31',lo='2025-01-01',hi='2026-11-30')}
_imp=real.impact
def impact(): s=_imp();return s.reindex(pd.date_range(s.index[0],'2026-12-31')).ffill()                      # frozen at its last measured value after 2024
real.impact=impact
def item(D,a,b,ent):
    """Everything known at a (plus the window's prices, given to every model) and the cascade of the real book at b."""
    A=D.b[a];r,lo=D.ret(a,b);c=A[:,7].astype(int);eth=np.log(D.eth[b]/D.eth[a]);h=A[:,1]+r[c];alive=A[:,1]+lo[c]>0;coll=A[:,3]*A[:,5]*np.exp(r[c])/D.eth[b]
    m=coll*np.minimum(1,1.13/A[:,6]) if D.name=='maker' else coll;f=np.column_stack([np.clip(A[:,1],0,3)-1,r[c]*2,lo[c]*2,np.clip(A[:,1]+lo[c],-1,3)-.7,np.log(A[:,2]*D.eth[a]+1)/5-2.5,np.clip(h,-1,3)-.7]);k=np.flatnonzero(alive);k=k[np.argsort(-m[k])]
    L=D.L[a];T=Map(D.b[b][:,1],D.b[b][:,2],D.L[b]);n=D.L[a]*A[:,2].sum();return dict(f=f[k],h=h[k],m=L*m[k],eh=ent[:,1],em=L*ent[:,2],y=T.excess(GRID),n=n,B=D.b[b],a=a)
def pad(v,n,fill): v=v[:n];return np.concatenate([v,np.full((n-len(v),)+v.shape[1:],fill)])
def stack(it): return {k:jnp.array(np.stack([pad(i[k],n,0. if k in('f','m','em') else 9.) for i in it]),jnp.float32) for k,n in(('f',NP),('h',NP),('m',NP),('eh',NE),('em',NE))}|dict(y=jnp.array([i['y'] for i in it],jnp.float32),n=jnp.array([i['n'] for i in it],jnp.float32))
def init(k): a,b,c=jax.random.split(k,3);return dict(W1=jax.random.normal(a,(6,H))/6**.5,b1=jnp.zeros(H),W2=jax.random.normal(b,(H,H))/H**.5,b2=jnp.zeros(H),W3=jnp.zeros((H,2)),b3=jnp.zeros(2),e=jnp.zeros(()))
def act(p,f): h=jnp.tanh(f@p['W1']+p['b1']);h=jnp.tanh(h@p['W2']+p['b2']);o=h@p['W3']+p['b3'];return .8*jnp.tanh(o[...,0]),jnp.exp(1.5*jnp.tanh(o[...,1]))
def book(p,x): d,r=act(p,x['f']);return jnp.concatenate([jnp.maximum(x['h']+d,1e-3),x['eh']]),jnp.concatenate([x['m']*r,x['em']*jnp.exp(p['e'])])
def curve(h,m): o=jnp.argsort(h);h,m=h[o],m[o];C=jnp.concatenate([jnp.zeros(1),jnp.cumsum(m)]);return h,C,jax.lax.cummax(h-C[:-1])
def shock_residual(h,m,y,d):
    """Distance from shock d to the interval of shocks at which the model's cascade reaches the drop d + y (closed form)."""
    h,C,A=curve(h,m);w=d+y
    def br(j): return jnp.maximum(jnp.where(j>0,A[jnp.maximum(j-1,0)],-1e3),w-C[j])
    return jnp.maximum(br(jnp.searchsorted(h,w-1e-5,side='left'))-d,0)+jnp.maximum(d-br(jnp.searchsorted(h,w+1e-5,side='right')),0)
def exact(h,m,d): h,C,A=curve(h,m);return C[jnp.searchsorted(A,d,side='right')]
def smooth(h,m,d,tau=.02,T=30): return jax.lax.scan(lambda y,_:(((d+y)[:,None]>h-6*tau)*jax.nn.sigmoid(((d+y)[:,None]-h)/tau)@m,None),jnp.zeros_like(d),None,length=T)[0]
def loss(p,x,m,mic):
    h,q=book(p,x)
    if m=='shock': return shock_residual(h,q,x['y'],G).mean()/.05
    if m=='exact simulator, autodiff': return jnp.abs(exact(h,q,G)-x['y']).mean()/x['n']*3
    if m=='smoothed': return jnp.abs(smooth(h,q,G[::3])-x['y'][::3]).mean()/x['n']*3
@partial(jax.jit,static_argnums=(3,4,6))
def train(k,X,V,m,steps,lr,bs):
    k0,k1=jax.random.split(k);p=init(k0);z=jax.tree.map(jnp.zeros_like,p);n=X['y'].shape[0]
    val=lambda p:jax.vmap(lambda x:jnp.abs(exact(*book(p,x),G)-x['y']).mean()/x['n'])(V).mean()
    def f(c,i):
        p,mu,nu,k=c;k,s=jax.random.split(k);x=jax.tree.map(lambda v:v[jax.random.randint(s,(bs,),0,n)],X);g=jax.grad(lambda p:jax.vmap(lambda x:loss(p,x,m,None))(x).mean())(p);g=jax.tree.map(jnp.nan_to_num,g);t=i+1;l=lr*.5*(1+jnp.cos(jnp.pi*i/steps))
        mu=jax.tree.map(lambda a,b:.9*a+.1*b,mu,g);nu=jax.tree.map(lambda a,b:.999*a+.001*b*b,nu,g);return (jax.tree.map(lambda p,a,b:p-l*(a/(1-.9**t)/(jnp.sqrt(b/(1-.999**t))+1e-8)),p,mu,nu),mu,nu,k),None
    def block(c,ts):
        c,best=c;c=jax.lax.scan(f,c,ts)[0];v=val(c[0]);b=v<best[0];return (c,(jnp.where(b,v,best[0]),jax.tree.map(lambda a,o:jnp.where(b,a,o),c[0],best[1]))),None
    return jax.lax.scan(block,((p,z,z,k1),(val(p),p)),jnp.arange(steps).reshape(-1,50))[0][1]                     # early stopping; step 0 is "nobody acts"
def run(src,name,Lm,split,methods,seeds,steps,lrs=(3e-4,1e-3,3e-3)):
    real.LMULT=Lm;S=SPLIT[split];D=real.Data(src,name,real.plus(S['hi'],28));ds=set(D.days);t0=time.time();P=lambda d,k:real.plus(d,k);items={}
    for i,d in enumerate(D.days):
        b,c=P(d,28),P(d,-28);wk=pd.Timestamp(d).weekday()==0
        if b in ds and c in ds and (wk or (i%3==0 and d<S['lo'])): e=real.pair(D,c,d)[1];items[d]=item(D,d,b,e[np.argsort(-e[:,2])])
    tr=[v for d,v in items.items() if P(d,28)<=S['train']];va=[v for d,v in items.items() if d>S['train'] and P(d,28)<=S['val']];te=[v for d,v in items.items() if S['lo']<=d<=S['hi'] and pd.Timestamp(d).weekday()==0];print(name,Lm,len(tr),len(va),len(te),'items',round(time.time()-t0),'s',flush=True)
    X,V=stack(tr),stack(va);E={};full=lambda h,m:Map(h,m,1.).excess(GRID)
    E['nobody acts']=[abs(full(i['h'],i['m'])-i['y'])/i['n'] for i in te];E['nobody acts, last month\'s entrants']=[abs(full(np.r_[i['h'],i['eh']],np.r_[i['m'],i['em']])-i['y'])/i['n'] for i in te];E['no cascade']=[i['y']/i['n'] for i in te];info={}
    for m in methods:
        t1=time.time();best=None
        for lr in lrs:
            v,Q=jax.vmap(lambda k:train(k,X,V,m,steps,lr,16))(jax.random.split(jax.random.PRNGKey(0),seeds));s=float(v.mean())
            if best is None or s<best[0]: best=(s,lr,Q)
        Q=best[2];o=[]
        for i in te:
            y=[]
            for j in range(seeds): p=jax.tree.map(lambda v:v[j],Q);d,r=(np.array(v,float) for v in act(p,jnp.array(i['f'],jnp.float32)));y.append(full(np.r_[np.maximum(i['h']+d,1e-3),i['eh']],np.r_[i['m']*r,i['em']*float(jnp.exp(p['e']))]))
            o.append(np.array(y))
        E[m]=[abs(y-i['y']).mean(0)/i['n'] for y,i in zip(o,te)];E[m+', averaged']=[abs(y.mean(0)-i['y'])/i['n'] for y,i in zip(o,te)];info[m]=dict(lr=best[1],val=best[0],seconds=time.time()-t1)
        print(m,info[m],round(float(np.mean(E[m])),4),round(float(np.mean(E[m+', averaged'])),4),'nobody acts',round(float(np.mean(E['nobody acts'])),4),flush=True)
    W={k:np.array([v.mean() for v in e]) for k,e in E.items()};b=W['nobody acts'];return dict(protocol=name,L=Lm,split=split,weeks=[i['a'] for i in te],error={k:v.tolist() for k,v in W.items()},minus_nobody={k:real.boot(v-b) for k,v in W.items()},info=info)
if __name__=='__main__':
    q=argparse.ArgumentParser();q.add_argument('books');q.add_argument('out');q.add_argument('--protocol',default='maker');q.add_argument('--L',type=float,default=1.);q.add_argument('--split',default='dev');q.add_argument('--methods',default='shock;exact simulator, autodiff;smoothed');q.add_argument('--seeds',type=int,default=5);q.add_argument('--steps',type=int,default=1000);a=q.parse_args()
    r=run(a.books,a.protocol,a.L,a.split,a.methods.split(';'),a.seeds,a.steps);json.dump(r,open(a.out,'w'),indent=1)
    for k,v in r['minus_nobody'].items(): print(f"{k:45s} {np.mean(r['error'][k]):.4f}  minus nobody acts {v[0]:+.4f} [{v[1]:+.4f}, {v[2]:+.4f}]")
