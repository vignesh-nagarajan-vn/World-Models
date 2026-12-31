"""Exact cascade map, its two-run certificate and shock-space scores. One sort gives the whole response curve, in closed form."""
import numpy as np
class Map:
    """Book (h, m) with linear impact L: the cascade ends at the least D with d + L * V(D) <= D."""
    def __init__(s,h,m,L):
        h=np.maximum(np.asarray(h,float),0);o=np.argsort(h,kind='stable');s.h=h[o];s.m=np.asarray(m,float)[o];s.L=L
        s.C=np.concatenate([[0.],np.cumsum(s.m)]);s.A=np.maximum.accumulate(s.h-L*s.C[:-1]) if len(h) else np.zeros(0)
    def excess(s,d): return s.L*s.C[np.searchsorted(s.A,np.asarray(d,float),side='right')]
    def D(s,d): return np.asarray(d,float)+s.excess(d)
    def V(s,x): return s.C[np.searchsorted(s.h,x,side='right')]
    def breach(s,w,side='left'):
        """Smallest shock whose cascade reaches level w (side='left') or passes it ('right')."""
        w=np.asarray(w,float);j=np.searchsorted(s.h,w,side=side);a=np.where(j>0,s.A[np.maximum(j-1,0)] if len(s.A) else -np.inf,-np.inf)
        return np.maximum(a,w-s.L*s.C[j])
    def radius(s,d,D):
        """Least c with D(d-c) <= D <= D(d+c): how large a shock error explains the outcome."""
        return np.maximum(np.maximum(s.breach(D-1e-12)-d,d-s.breach(D+1e-12,'right')),0)
    def band(s,d,c,th):
        """Model excess at a shock moved by c, plus the share th of c spent on amounts (Theorem B with zeta=(1-th)c, eta=th*c)."""
        return s.excess(d+c)+th*c
    def signed(s,d,E,th,top=60.):
        """Shock errors (u, l), u <= l, that explain an excess E: E is in [band(a), band(b)] iff a <= l and b >= u. By bisection."""
        d=np.asarray(d,float);o=[]
        for side in(0,1):
            lo,hi=np.full(d.shape,-top),np.full(d.shape,top)
            for _ in range(38): m=(lo+hi)/2;v=s.band(d,m,th);up=(v>=E-1e-12) if side==0 else (v>E+1e-12);hi=np.where(up,m,hi);lo=np.where(up,lo,m)
            o.append(hi if side==0 else lo)
        return o
    def width(s,d,c): return s.D(d+c)-s.D(d-c)
    def lam(s,d,bw=.01):
        """The paper's branching ratio: L times the largest smoothed density on [d, max(D, d + bw)]."""
        x=np.arange(-.05,2.5,.0025);H=np.histogram(s.h,bins=np.append(x,x[-1]+.0025)-.00125,weights=s.m)[0]/.0025
        k=np.arange(-20,21)*.0025;K=np.exp(-.5*(k/bw)**2);f=s.L*np.convolve(H,K/K.sum(),'same');e=np.maximum(s.D(d),d+bw)
        return np.array([f[(x>=a-1e-9)&(x<=min(b,2.4)+1e-9)].max() if a<2.4 else 0. for a,b in zip(d,e)])
def lfp(h,m,L,d):
    D=d
    while True:
        N=d+L*m[h<=D].sum()
        if N<=D+1e-13: return D
        D=N
if __name__=='__main__':
    rng=np.random.default_rng(0);bad=0
    for _ in range(3000):
        n=rng.integers(1,30);h=rng.uniform(0,1,n);h=np.round(h*8)/8 if rng.random()<.4 else h;m=rng.exponential(.05,n);L=rng.uniform(.1,3);M=Map(h,m,L);d=rng.uniform(0,1)
        D=lfp(h,m,L,d);bad+=abs(D-M.D(d))>1e-9
        w=rng.uniform(0,2);b=float(M.breach(w));bad+=not(M.D(b+1e-7)>=w-1e-6 and (M.D(b-1e-7)<w+1e-6))
        D2=D*rng.uniform(.6,1.4);D2=max(D2,d);c=float(M.radius(d,D2));bad+=not(M.D(d-c-1e-7)<=D2+1e-6 and M.D(d+c+1e-7)>=D2-1e-6);bad+=c>1e-5 and (M.D(d-.99*c+1e-9)<=D2 and M.D(d+.99*c-1e-9)>=D2)
        th=rng.uniform(.02,1);E=rng.uniform(0,1.2)*max(M.excess(9.),.01);u,l=(float(x) for x in M.signed(d,E,th));bad+=not(M.band(d,u,th)>=E-1e-6 and M.band(d,u-1e-6,th)<=E+1e-6 and M.band(d,l,th)<=E+1e-6 and u<=l+1e-7)
        # Theorem B with both errors: thresholds moved by at most z, amounts moved by at most e in total
        z=rng.uniform(0,.05);k=n//2;m2=m.copy();m2[k:]*=rng.uniform(.8,1.2,n-k);e=L*abs(m2-m).sum();T=Map(np.maximum(h+rng.uniform(-z,z,n),0),m2,L);c=z+e;x=T.excess(d)
        bad+=c>0 and not(M.band(d,-c,e/c)<=x+1e-9 and x<=M.band(d,c,e/c)+1e-9)
    print('closed form against round-by-round cascade, breach shocks, radius, signed radius and Theorem B bracket: failures',bad,'of',6*3000)
