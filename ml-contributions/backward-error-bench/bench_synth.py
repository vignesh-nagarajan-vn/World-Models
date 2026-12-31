"""Controlled tests with known truth: S1 criticality and horizon, S2 hybrid against fully learned models with the same information."""
import numpy as np,json,sys,time
from core import Map
OUT='results/'
def s1():
    rng=np.random.default_rng(0);d=np.linspace(0,.5,2001);z=.01;R={}
    for lam in (.2,.5,.8,.9,.95,1.,1.1,1.5):
        r=[]
        for _ in range(60):
            n=2000;h=rng.uniform(0,1.,n);m=np.full(n,1/n);e=rng.choice([-z,z])*np.ones(n) if _%2 else rng.uniform(-z,z,n);a,b=Map(h,m,lam),Map(h+e,m,lam)
            q=abs(a.D(d)-b.D(d));r.append((q.max()/z,q.mean()/z,(max(a.excess(.5),b.excess(.5)))/.5))
        r=np.array(r);R[lam]=dict(worst=r[:,0].mean(),average=r[:,1].mean(),average_max=r[:,1].max(),average_bound=r[:,2].max(),pointwise_theory=lam/(1-lam) if lam<1 else None)
    H={}
    for K in (1,2,4,8,16,32,64,128):       # rounds of the cascade as the horizon, slope 1.1: the usual bound is a geometric sum
        w=[];av=[];rad=[]
        for s in range(40):
            h=rng.uniform(0,1,500);m=np.full(500,1/500);hh=h+rng.uniform(-z,z,500);dd=np.linspace(0,.5,401)
            def roll(h,x): 
                D=x.copy();o=np.sort(h)
                for _ in range(K): D=x+1.1*np.searchsorted(o,D,side='right')/500
                return D
            A=roll(h,dd);B=roll(hh,dd);w.append(abs(A-B).max()/z);av.append(abs(A-B).mean()/z)
            eta=1.1*max(abs(np.searchsorted(np.sort(h),np.r_[h,hh],side='right')-np.searchsorted(np.sort(hh),np.r_[h,hh],side='right')))/500
            rad.append(((roll(hh,dd-eta)<=A+1e-9)&(A<=roll(hh,dd+eta)+1e-9)).mean())
        H[K]=dict(worst=np.mean(w),average=np.mean(av),lipschitz_bound=float(sum(1.1**k for k in range(K+1))),bracket_holds=float(np.mean(rad)))
    return dict(criticality=R,horizon=H)
def books(rng,N,n=128):
    """Mixture books: background plus walls, impact mass from subcritical to supercritical."""
    H=np.empty((N,n));A=np.empty((N,n))
    for i in range(N):
        k=rng.integers(0,4);H[i]=rng.gamma(2.,rng.uniform(.1,.4),n)
        for _ in range(k): j=rng.random(n)<rng.uniform(.05,.25);H[i,j]=rng.uniform(.05,.8)
        w=rng.pareto(1.6,n)+.05;A[i]=w/w.sum()*rng.uniform(.1,1.5)
    return H,A
def hist(H,A,d,nb=40):
    e=np.linspace(0,1.6,nb+1);N=len(H);F=np.zeros((N,nb+1))
    for i in range(N): F[i,:nb]=np.histogram(H[i],bins=e,weights=A[i])[0];F[i,nb]=A[i][H[i]>=1.6].sum()
    return F
def feats(F,b,d):
    """Threshold histogram, its cumulative form, total, and the histogram re-centred on the shock."""
    C=np.cumsum(F,1);e=np.linspace(0,1.6,F.shape[1]);rel=np.stack([[np.interp(x+t,e,C[i]) for t in (0,.02,.05,.1,.2,.4)] for i,x in zip(b,d)]);return np.column_stack([d,rel,C[b],F[b]])
def agg(H,A,b,d):
    S=np.column_stack([A.sum(1),(H*A).sum(1)/A.sum(1),np.sqrt((H**2*A).sum(1)/A.sum(1)),A.max(1),H.min(1)]);return np.column_stack([d,S[b]])
def s2(steps=4000,Ntr=4000,seeds=(0,1,2)):
    from learned import MLP,SetNet,gbm
    grid=np.linspace(.01,.5,50);res={}
    for z in (0.,.005,.01,.02,.04,.08):
        rr={}
        for sd in seeds:
            if z not in (0.,.01,.04) and sd: continue
            rng=np.random.default_rng(100+sd);H,A=books(rng,Ntr+400);Hn=np.maximum(H+rng.uniform(-z,z,H.shape),0);T=np.array([Map(h,a,1.).excess(grid) for h,a in zip(H,A)])
            hy=np.array([Map(h,a,1.).excess(grid) for h,a in zip(Hn,A)]);te=np.arange(Ntr,Ntr+400);tb=np.repeat(np.arange(Ntr),8);td=rng.uniform(0,.52,len(tb))
            ty=np.array([Map(H[i],A[i],1.).excess(td[8*i:8*i+8]) for i in range(Ntr)]).ravel();eb=np.repeat(te,50);ed=np.tile(grid,400);Y=T[te]
            e=lambda P:float(abs(P.reshape(400,50)-Y).mean());o={'Exact rules on noisy agents':e(hy[te]),'No cascade':e(np.zeros((400,50)))}
            o['Theorem C bound']=float(np.mean([z*max(Map(H[i],A[i],1.).excess(.5+z),Map(Hn[i],A[i],1.).excess(.5+z))/.49 for i in te]))
            F=hist(Hn,A,None);X=feats(F,tb,td);XE=feats(F,eb,ed);o['Boosted trees, threshold histogram']=e(gbm(X,ty,sd).predict(XE))
            o['Boosted trees, aggregates only']=e(gbm(agg(Hn,A,tb,td),ty,sd).predict(agg(Hn,A,eb,ed)))
            M=MLP(steps=steps,seed=sd).fit(X,ty,tb);P=M.predict(XE);o['Smooth network, threshold histogram']=e(P)
            N=SetNet(steps=steps,seed=sd).fit(Hn,A,tb,td,ty);P2=N.predict(Hn,A,eb,ed);o['Set encoder, every position']=e(P2)
            # Theorem D: at each book's largest jump, the floor implied by the network's measured sensitivity
            fine=np.linspace(0,.52,521);hit=[];
            for i in te[:120]:
                g=Map(H[i],A[i],1.).excess(fine);j=int(np.argmax(np.diff(g)));J=g[j+1]-g[j];p=N.predict(Hn,A,np.full(521,i),fine);s=abs(np.diff(p)).max()/.001+1e-9
                if J>.05 and J/(2*s)<min(fine[j],.52-fine[j]): k=abs(fine-fine[j]-.0005)<=J/(2*s)+.001;hit.append((J**2/(4*s),(abs(p-g)[k]).sum()*.001))
            hit=np.array(hit);o['_floor_holds']=float((hit[:,1]>=.9*hit[:,0]).mean()) if len(hit) else None;o['_floor_n']=len(hit)
            for k,v in o.items(): rr.setdefault(k,[]).append(v)
            print(z,sd,{k:(round(v,4) if v is not None else v) for k,v in o.items()},flush=True)
        res[z]=rr
    return res
def s3(z=.02):
    """Learning curve: do the learned rivals catch up with more books? Same test books throughout."""
    from learned import MLP,gbm
    grid=np.linspace(.01,.5,50);rng=np.random.default_rng(77);Hte,Ate=books(rng,400);noise=lambda H:np.maximum(H+rng.uniform(-z,z,H.shape),0);Hn=noise(Hte);Y=np.array([Map(h,a,1.).excess(grid) for h,a in zip(Hte,Ate)])
    eb,ed=np.repeat(np.arange(400),50),np.tile(grid,400);XE=feats(hist(Hn,Ate,None),eb,ed);e=lambda P:float(abs(P.reshape(400,50)-Y).mean());o={'z':z,'Exact rules on noisy agents':e(np.array([Map(h,a,1.).excess(grid) for h,a in zip(Hn,Ate)])),'curve':{}}
    for N in(500,2000,8000,32000):
        H,A=books(rng,N);b=np.repeat(np.arange(N),4);d=rng.uniform(0,.52,len(b));y=np.array([Map(H[i],A[i],1.).excess(d[4*i:4*i+4]) for i in range(N)]).ravel();X=feats(hist(noise(H),A,None),b,d)
        o['curve'][N]={'Boosted trees, threshold histogram':e(gbm(X,y).predict(XE)),'Smooth network, threshold histogram':e(MLP(steps=3000).fit(X,y,b).predict(XE))};print(N,o['curve'][N],flush=True)
    return o
if __name__=='__main__':
    t=time.time();w=sys.argv[1]
    r=s1() if w=='s1' else s3() if w=='s3' else s2(*(int(x) for x in sys.argv[2:4]))
    json.dump(r,open(OUT+f'synth_{w}.json','w'),indent=1);print(json.dumps(r,indent=0)[:3500] if w=='s1' else '', round(time.time()-t),'s')
