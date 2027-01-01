"""Numerical checks for shock-matching.md (numpy and scipy, seconds). Exits nonzero on failure."""
import numpy as np
from scipy.optimize import minimize_scalar
rng=np.random.default_rng(0);bad=0
def check(name,ok,info=''):
    global bad;bad+=not ok;print(('ok   ' if ok else 'FAIL ')+name,info)
# Theorem 1: random monotone linear recursions, the ratio is the stated average and stays in the one-step range
worst=0;ok=True;up=0
for _ in range(300):
    n,T=rng.integers(1,6),rng.integers(1,80);J=rng.exponential(1.4/n,(T,n,n))*(rng.random((T,n,n))<.7);d=rng.exponential(1,(T,n))+1e-3;r=rng.normal(size=(T,n));b=r*d;a=s=np.zeros(n);W=np.zeros((n,T,n))
    for t in range(T): a=J[t]@a+b[t];s=J[t]@s+d[t];W=np.einsum('ij,jrk->irk',J[t],W);W[:,t]+=np.diag(d[t])
    q=a/s;w=W/s[:,None,None];ok&=np.allclose((w*r).sum((1,2)),q,atol=1e-7) and np.allclose(w.sum((1,2)),1) and (q<=r.max()+1e-9).all() and (q>=r.min()-1e-9).all();up=max(up,np.abs(a).max())
check('Theorem 1, average with weights summing to one',ok,f'largest outcome gradient seen {up:.1e}, largest ratio bounded by the one-step maximum')
ok=True
for _ in range(300):
    n=rng.integers(1,8);J=rng.random((n,n));J*=rng.uniform(.1,.999)/max(abs(np.linalg.eigvals(J)));G=np.linalg.inv(np.eye(n)-J);d=rng.exponential(1,n);r=rng.normal(size=n);ok&=(abs(G@(r*d))<=abs(r).max()*(G@d)*(1+1e-9)).all()
check('Theorem 1, equilibria up to spectral radius 0.999',ok)
# Theorem 2
ok=True;tight=0
for _ in range(300):
    n,T=rng.integers(1,6),rng.integers(1,60);J=rng.normal(0,1/n**.5,(T,n,n));d=rng.normal(size=(T,n));r=rng.uniform(-1,1,(T,n));a=m=np.zeros(n)
    for t in range(T): a=J[t]@a+r[t]*d[t];m=abs(J[t])@m+abs(d[t])
    ok&=(abs(a)<=m*(1+1e-9)).all()
check('Theorem 2, majorant bound with any signs',ok)
# Theorem 4: running maximum against a round-by-round cascade, and its derivative against finite differences
f1=f2=0
for _ in range(2000):
    N=rng.integers(1,25);h=np.sort(rng.random(N));q=rng.exponential(.05,N);L=rng.uniform(.1,4);Q=np.r_[0,np.cumsum(q)];u=rng.random();D=u
    while True:
        E=u+L*q[h<=D].sum()
        if E==D: break
        D=E
    k=int((h<=D).sum());A=np.maximum.accumulate(h-L*Q[:-1]);f1+=k!=np.searchsorted(A,u,side='right')
    k=rng.integers(1,N+1);v=h[:k]-L*Q[:k];i=v.argmax();e=1e-7
    if k>1 and np.partition(v,-2)[-1]-np.partition(v,-2)[-2]>1e-5: f2+=abs((np.max(h[:k]-(L+e)*Q[:k])-v.max())/e+Q[i])>1e-5
check('Theorem 4, closed form equals the simulated cascade, and its derivative is exact',f1+f2==0,f'{f1},{f2} failures')
# Theorem 5: the loss we train bounds the mean outcome error
worst=0
for _ in range(3000):
    n=400;w=rng.gamma(rng.choice([.1,1,5]),size=n)+1e-9;s=w/w.mean()*rng.uniform(.3,3);R=s.mean();q=rng.gamma(rng.choice([.5,2,20]),size=n);q/=q.mean();a=rng.random(n)
    e=R*[a,(a<rng.random())*1.,(s>np.quantile(s,rng.random()))*1.,(s<np.quantile(s,rng.random()))*1.][rng.integers(4)];b=R*np.sqrt(q.max()*(q*e/s).mean());worst=max(worst,(q*e).mean()/b if b>0 else 0)
check('Theorem 5, training loss bounds mean outcome error',worst<=1+1e-9,f'largest ratio {worst:.3f}; 1 is attained at constant slope')
# Corollary 1: relative efficiency for the start and the spread parameter
for t in(10.,1000.):
    z=1/(1-np.linspace(0,1-1/t,4_000_001));E=lambda f:np.trapezoid(f,dx=1)/(f.size-1);re=lambda r:E(z**2*r**2)*E(r**2)/E(z*r**2)**2;a,b=re(z*0+1),re(z);ta,tb=t*(1-1/t)**2/np.log(t)**2,4/3*(t*t+t+1)/(t+1)**2
    check(f'Corollary 1, t={t:.0f}',abs(a/ta-1)<1e-3 and abs(b/tb-1)<1e-3,f'start {a:.3f} against {ta:.3f}, spread {b:.4f} against {tb:.4f}')
# Corollary 1 for a density (1-l)^a: growth of both efficiencies between t=1e4 and t=1e8, and the finite limit for -1<a<1
wrong=[];worst=0.
for a in(-.5,.25,.5,1.25,1.5,2.,2.5,2.75,3.5,4.):
    V=[]
    for t in(1e4,1e8):
        x=np.linspace(-np.log(t),0,2_000_001);I=lambda p:np.trapezoid(np.exp((p+1)*x),x);V.append((I(a-2)*I(a)/I(a-1)**2,I(a-4)*I(a-2)/I(a-3)**2))
    grow=[V[1][i]/V[0][i]>3 for i in(0,1)]
    if grow!=[a<=1,1<=a<=3]: wrong.append(a)
    if a<1: worst=max(worst,abs(V[1][1]/((2-a)**2/((3-a)*(1-a)))-1))
check('Corollary 1, unbounded for the start iff a<=1 and for the spread iff 1<=a<=3',not wrong and worst<.02,f'failures {wrong}, limit off by at most {worst:.4f}')
# Theorem 5 for the exact residual: random step models and truths on uniform shocks; and the extremal case
ok=True;close=0;g=np.linspace(0,1,4001);du=g[1]
def gen(M,N,g):
    """|v|: least shift with N(u) between M(u-v) and M(u+v), on a grid of a monotone step function M."""
    lo=np.searchsorted(M,N,side='left');hi=np.searchsorted(M,N,side='right')-1;i=np.arange(len(g));return np.maximum(np.maximum(lo-i,i-hi),0)*du
for _ in range(400):
    k=rng.integers(1,6);a=np.sort(rng.random(k));b=np.clip(a+rng.normal(0,rng.choice([.003,.03,.2]),k),0,1);J=rng.exponential(1,k);M=(g[:,None]>=a)@J;N=(g[:,None]>=np.sort(b))@J;N=np.clip(N,M[0],M[-1]);v=gen(M,N,g);e=v.mean();l=abs(M-N).mean();R=M[-1]-M[0]
    if e>1e-3: ok&=l<=2*R*np.sqrt(e+2*du)+1e-9;close=max(close,l/(2*R*np.sqrt(e+1e-12)))
M=(g>=.5)*1.;N=np.where(abs(g-.5)<.1,1-M,M);v=np.where(abs(g-.5)<.1,abs(g-.5),0);check('Theorem 5, mean residual bounds mean outcome error',ok,f'largest ratio in random cases {close:.2f}; extremal case {abs(M-N).mean()/(2*np.sqrt(v.mean())):.3f}')
# Theorem 6: variance of the start coefficient under three losses, against theory
def fit(x,y,w): o=np.argsort(y/x);r=(y/x)[o];c=np.cumsum((w*x)[o]);return r[np.searchsorted(c,c[-1]/2)]
print('     relative variance of outcome loss against shock matching (theory, simulated)')
for eps in(.5,.1,.02):
    E=[];lam=rng.uniform(0,1-eps,(3000,400));s=1/(1-lam);u=rng.uniform(.5,1.5,lam.shape);y=s*(u+.1*rng.laplace(size=lam.shape));th=np.mean(s**2*u**2)*np.mean(u**2)/np.mean(s*u**2)**2
    a=[fit(s_*u_,y_,np.ones(400)) for s_,u_,y_ in zip(s,u,y)];b=[fit(s_*u_,y_,1/s_) for s_,u_,y_ in zip(s,u,y)];r=np.var(a)/np.var(b);check(f'Theorem 6, eps={eps}',abs(r/th-1)<.35,f'{th:.2f} {r:.2f}')
# Theorem 7
for l,sg in((.5,.2),(.9,.1)):
    u=rng.uniform(-1,1,2_000_000);e=sg*rng.normal(size=u.size);x=(u+e)/(1-l);lh=(x*(x-u)).mean()/(x*x).mean();th=l+(1-l)*sg**2/(1/3+sg**2);check(f'Theorem 7, lambda={l}',abs(lh-th)<2e-3,f'{lh:.4f} against {th:.4f}')
raise SystemExit(bad>0)
