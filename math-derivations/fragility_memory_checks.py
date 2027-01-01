"""Numerical checks for fragility-memory.md: every theorem, plus the trained layer against a brute-force crowd of agents.
Run: python math-derivations/fragility_memory_checks.py   (about a minute, exits nonzero on failure)"""
import sys,os,numpy as np
rng=np.random.default_rng(0);bad=[]
def check(name,ok,info=''): print(('PASS ' if ok else 'FAIL ')+name+('  '+info if info else ''));bad.append(name) if not ok else None
def state(q,w,K,b,T,S): # recurrent form on levels S
    M=np.zeros(len(S));H=[M.copy()]
    for t in range(T): M=q[t]*M+w[t]*K(b[t]-S);H.append(M.copy())
    return np.array(H)
# 1a, 1b, 1c
T=40;S=np.arange(-60,20);kv=rng.dirichlet(np.ones(50));K=lambda d:np.where((d>=1)&(d<=50),kv[np.clip(d-1,0,49)],0.);b=np.cumsum(rng.integers(-3,4,T));w=rng.uniform(0,1,T);k=rng.uniform(0,1,(T,len(S)))*(rng.random((T,len(S)))<.3);q=(1-k)*rng.uniform(.6,1,(T,len(S)));H=state(q,w,K,b,T,S)
A=np.array([[sum(w[s]*K(b[s]-l)*np.prod(q[s+1:t,i]) for s in range(t)) for i,l in enumerate(S)] for t in(0,5,20,39)]);check('1a attention form equals the recurrent form',np.allclose(A,H[[0,5,20,39]]))
sp=[sum(k[t,i]*np.prod(q[s+1:t,i]) for t in range(s+1,T))+np.prod(q[s+1:T,i]) for s in(0,7,20) for i in range(0,80,7)];check('1c no unit of mass is spent twice',max(sp)<=1+1e-12,f'largest total {max(sp):.3f}')
# with certain failure and no quiet exits the weight is F(drawdown now) - F(drawdown before)
p=np.cumsum(rng.integers(-2,3,T+1));S2=np.arange(p.min()-60,p.max()+1);M=np.zeros(len(S2));F=np.r_[0,np.cumsum(kv)];ok=True;cdf=lambda d:F[np.clip(d,0,50)]
for t in range(T):
    M=M+w[t]*K(p[t]-S2);hit=(S2>=p[t+1])&(S2<p[t]);o=M[hit].sum();dd=lambda s,u:max(0,p[s]-p[s:u+1].min());ok&=np.isclose(o,sum(w[s]*(cdf(dd(s,t+1))-cdf(dd(s,t))) for s in range(t+1)));M=np.where(hit,0,M)
check('1b special case: weights are increments of the kernel at the running drawdown',ok)
# 2a, 2b
r=[]
for _ in range(3000):
    n=rng.integers(2,12);qq=rng.uniform(0,1,n);KK=rng.dirichlet(np.ones(n)*.3);m,m2=rng.dirichlet(np.ones(n)*.3),rng.dirichlet(np.ones(n)*.3);f=lambda m:qq*m+(1-(qq*m).sum())*KK;r.append(np.abs(f(m)-f(m2)).sum()/(qq.max()*np.abs(m-m2).sum()))
check('2a one step shrinks the distance of two states by the largest survival rate',max(r)<=1+1e-9,f'largest ratio {max(r):.3f}')
n=30;KK=rng.dirichlet(np.ones(n));K2=KK+rng.normal(0,.002,n);K2=np.clip(K2,0,None);K2/=K2.sum();m=m2=KK;mx=0;c=.97
for t in range(4000): qq=rng.uniform(.8,c,n);m=qq*m+(1-(qq*m).sum())*KK;m2=qq*m2+(1-(qq*m2).sum())*K2;mx=max(mx,np.abs(m-m2).sum())
e=(1-.8)*np.abs(KK-K2).sum();check('2b error after 4000 steps stays under e/(1-c)',mx<=e/(1-c)+1e-9,f'{mx:.4f} against {e/(1-c):.4f}')
# 3a
m=rng.uniform(0,1,30);pi=.3;one=pi*m.sum();x=m.copy();tot=0
for i in np.array_split(np.arange(30),7): tot+=pi*x[i].sum();x[i]*=1-pi
check('3a a crash equals the same fall in seven calm moves',np.isclose(one,tot))
# 3b, 3c, 3d, 3
mm=25;kv=rng.dirichlet(np.ones(mm));v=np.r_[1.,rng.uniform(0,.03,mm-1)];Phi=np.array([[v[i-j] if j<=i else 0 for j in range(mm)] for i in range(mm)]);y=Phi@kv
M=np.zeros(200);lev=-np.arange(200);o=[]   # step t: the signal arrives at level -t, what sits there fails, then v[t] is written from -t
for t in range(mm+1): h=lev==-t;o.append(M[h].sum());M[h]=0;M=M+(v[t] if t<mm else 0)*np.array([kv[d-1] if 1<=d<=mm else 0 for d in(-t-lev)])
o=o[1:]
check('3b a slow decline outputs the convolution of writes and kernel',np.allclose(o,y));check('3c the kernel is recovered exactly from it',np.allclose(np.linalg.solve(Phi,y),kv))
g=v[0]-v[1:].sum();worst=0;wc=0
for eps in(1e-4,1e-3,1e-2):
    for _ in range(400): d=np.linalg.solve(Phi,rng.choice([-1,1],mm)*eps);worst=max(worst,np.abs(d).max()/(eps/g));nn=rng.integers(1,mm+1);wc=max(wc,abs(d[:nn].sum())/(nn*eps/g))
check('3d kernel error is at most eps/gamma',worst<=1+1e-9,f'worst ratio {worst:.2f}');check('3  crash of n levels is off by at most n eps/gamma',wc<=1+1e-9,f'worst ratio {wc:.2f}')
# 4
ok=True;ex=0
def stop(u,G):
    D=u
    for _ in range(500):
        E=u+G(D)
        if E<=D+1e-13: break
        D=E
    return D
for _ in range(300):
    h=np.sort(rng.uniform(0,1,40));mt=rng.dirichlet(np.ones(40));mh=np.clip(mt+rng.normal(0,.004,40),0,None);L=rng.uniform(.3,2.);G=lambda m:(lambda D:L*m[h<=D+1e-12].sum());e=L*np.abs(np.cumsum(mt-mh)).max();u=rng.uniform(0,.5);a,b_,c_=stop(u-e,G(mh)),stop(u,G(mt)),stop(u+e,G(mh));ok&=(a<=b_+1e-9)and(b_<=c_+1e-9);ex=max(ex,c_-a)
check('4  the true cascade ends between the modelled ones at shocks -e and +e',ok,f'widest interval {ex:.2f}, so near a wall the bracket is honest but wide')
# 5
a=.3;xi=3.;x=xi;pr=1.;seen=0;ok=True
for t in range(200): o=rng.uniform(0,.05);yy=x*o;x=x/((a+yy)/(a+o));pr*=a/(a+yy);seen+=yy;ok&=np.isclose(x-1,(xi-1)*pr) and abs(x-1)<=abs(xi-1)/(1+seen/a)+1e-12
check('5  corrections shrink the error by the product a/(a+y), within the stated rate',ok,f'a crowd three times too large is off by {100*(x-1):.2f}% after 200 small failures')
# the trained layer itself against a brute-force crowd
sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),'../ml-contributions/fragility-memory'))
import jax,jax.numpy as jnp,core
cfg=core.Cfg(W=.01,G=100,KN=10,dmin=.02,dmax=.9,ne=0,flags=('certain','noadapt','flat','noassim'));par=core.init(cfg,1);par['k']=jnp.array(rng.normal(0,1,(2,10)),jnp.float32);par['h']=jnp.full((2,10),-4.);par['hv']=jnp.full((2,10),-30.);KP=np.asarray(core.kernel(par,cfg))[0];leave=1-np.exp(-float(core.sp(-4.)));T=300;N=400000
u=np.r_[500.5,500.5+np.cumsum(rng.integers(-3,4,T)+rng.integers(-1,2,T)*rng.integers(0,8,T))];lo=np.minimum(u[:-1],u[1:])-rng.integers(0,3,T)-.5+1e-3;hi=np.maximum(u[:-1],u[1:])+rng.integers(0,3,T)+.5-1e-3
one=lambda a:jnp.array(a,jnp.float32)[:,None];Z=(jnp.ones((T,1),bool),one(u[:-1]),one(u[1:]),one(lo),one(hi),one(np.ones(T)),one(np.zeros(T)),one(np.ones(T)),jnp.zeros((T,1,1)),jnp.zeros((T,1,2)))
st=(jnp.array(KP,jnp.float32)[None],jnp.zeros((1,2,2)));_,o=core.run(par,cfg,st,Z);o=np.asarray(o)[:,0]
sim=[]
for side in(0,1):
    sg=1 if side==0 else -1;lev=np.floor(u[0])-sg*rng.choice(cfg.G,N,p=KP[side]/KP[side].sum());f=[]
    for t in range(T):
        d=(lev+1>lo[t])&(lev<=np.floor(u[t])) if side==0 else (lev<hi[t])&(lev>=np.floor(u[t]));fr=np.clip((lev+1)-lo[t],0,1) if side==0 else np.clip(hi[t]-lev,0,1);d&=rng.random(N)<fr;f.append(d.mean());g=d|(rng.random(N)<leave)|(np.abs(lev-np.floor(u[t+1]))>=cfg.G);lev[g]=np.floor(u[t+1])-sg*rng.choice(cfg.G,g.sum(),p=KP[side]/KP[side].sum())
    sim.append(f)
sim=np.array(sim).T;z=np.abs(sim-o)/np.sqrt(np.maximum(o*(1-o),1e-7)/N+1e-12);check('layer = crowd of 400,000 simulated agents, step by step over 300 steps',np.quantile(z,.99)<4 and np.corrcoef(sim.ravel(),o.ravel())[0,1]>.9999,f'correlation {np.corrcoef(sim.ravel(),o.ravel())[0,1]:.6f}, 99% of errors under {np.quantile(z,.99):.1f} standard errors')
# Theorem 6: evidence that fades with exposure
rng6=np.random.default_rng(6);w1=w2=w3=True
for _ in range(300):
    c,a6,r=rng6.uniform(.5,20),rng6.uniform(1e-3,.1),rng6.uniform(0,3);b6=rng6.exponential(rng6.uniform(.001,.5),60);Y0,B0=rng6.uniform(0,1/c,2);Y,B,E=Y0,B0,0.
    for x in b6:
        Y,B,E=np.exp(-c*x)*(Y+r*x),np.exp(-c*x)*(B+x),E+x;w1&=B<=1/c+1e-12;w2&=abs((a6+Y)/(a6+B)-r)<=(a6*abs(1-r)+np.exp(-c*E)*abs(Y0-r*B0))/(a6+B)+1e-9
    C0=rng6.uniform(0,2);E=0.
    for x in b6:
        E+=x
        if E<=a6+C0: w3&=(a6+C0)/(a6+C0+E)>=.5-1e-12
check('6a evidence never exceeds 1/c',w1);check('6b recovery after a crash',w2);check('6c without fading the level stays above one half',w3)
print('all checks passed' if not bad else f'{len(bad)} FAILED: {bad}');sys.exit(bool(bad))
