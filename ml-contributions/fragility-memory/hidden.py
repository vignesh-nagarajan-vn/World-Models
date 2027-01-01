"""The stress-test layer and its recurrent rivals, all trained and scored with the running hour hidden.

  python3 hidden.py STEPS.npz FIT_FROM FIT_TO SCORE_FROM SCORE_TO MODEL calm|all SEED OUT_DIR [new=STEPS.npz:OUT_DIR ...] [lr=X] [ep=PASSES] [hz=HOURS]
  MODEL: ours | gru | ssm | nomem, or an ablation of ours: ours-nocap, ours-nocorrect, ours-noadapt, ours-nospeed,
         ours-fresh (the crowd is redrawn at every step, so it remembers nobody)

A stress test asks: given everything up to now and a price path for the next hour, how much is force-sold? Every model is run twice side by side.
The TRUE run sees what happens. At the start of each hour the HIDDEN run copies its state, then lives on the price path alone: volume, open interest and
liquidations of the hour are withheld, and it must live with its own predictions. Only the hidden run is trained and scored. Nothing of the hour but its price is used.

The layer. State per contract and side (longs, shorts), sizes in shares of open interest:
  M[g]   population by distance to failure, 160 cells of 0.5%          E[2]   running means of the price, 5 and 30 minutes
  g      liquidations seen and liquidations expected, both fading      Q      open interest since the hour began (hidden run)
One step with price range [lo, hi], n five-minute units and turnover v:
  read      crossed = population whose level lies inside the range
  fail      share pi = base * level * speed.  level = (a + seen) / (a + expected).  speed = 1 + sum_k w_k (distance below running mean k)^r_k
  erase     the whole failed share leaves the population
  correct   true run only: population near the price is rescaled by (q + seen now) / (q + expected now)
  decay     exits with time and with turnover, by distance
  move      cells shift with the price
  refill    whoever is missing enters with a learned distribution of distances; the total is open interest, which the hidden run predicts itself
Evidence in `level` fades with time and with exposure, so one crash cannot outweigh all later days. No parameter belongs to a contract: 106 numbers in all."""
import sys,time,os,pickle,numpy as np,pandas as pd,jax,jax.numpy as jnp
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)));import core
from rivals import ap,norm,dense
sp=jax.nn.softplus;H=lambda d:int(np.datetime64(d).astype('datetime64[h]').astype(int));CALM=.03;KN=14;G=160;W=.005;kn=np.geomspace(.004,.8,KN);bins=(np.arange(G)+.5)*W;J=jnp.arange(G);CH=1024
def basis():
    x=np.log(bins);k=np.log(kn);i=np.clip(np.searchsorted(k,x)-1,0,KN-2);f=np.clip((x-k[i])/(k[i+1]-k[i]),0,1);A=np.zeros((G,KN));A[np.arange(G),i]=1-f;A[np.arange(G),i+1]+=f;return jnp.array(A,jnp.float32)
AB=basis()
class Data:
    """steps [contract, step, (hour, n, hi, lo, close, volume, open interest, long and short liquidations)] -> inputs of every model"""
    def __init__(s,f,hz=1):
        A=np.load(f)['A'].astype(np.float64);s.C,s.N,_=A.shape;h,n,hi,lo,c,v,oi,qL,qS=(A[...,k] for k in range(9));ok=np.isfinite(h);ok[:,1:]&=np.isfinite(h[:,:-1]);ok[:,0]=False;gap=np.zeros(ok.shape,bool);gap[:,1:]=ok[:,1:]&(h[:,1:]-h[:,:-1]>1);z=lambda a,d=0.:np.where(ok,a,d);c0=z(np.roll(c,1,1));o0=z(np.roll(oi,1,1),1.);s.ok=ok;s.hr=z(h,-1).astype(int)
        seg=np.where(ok,s.hr//hz,-1);key=np.where(ok,np.arange(s.C)[:,None]*10**7+seg,-1);s.uk,inv=np.unique(key,return_inverse=True);s.inv=inv=inv.reshape(key.shape);G_=lambda a,f:getattr(pd.Series(a.ravel()).groupby(inv.ravel()),f)().values
        first=np.ones_like(ok);first[:,1:]=seg[:,1:]!=seg[:,:-1];p0=G_(c0,'first');o1=G_(o0,'first');Y=(np.stack([z(qL),z(qS)],-1)/o1[inv][...,None]).clip(0,1)
        s.HD=np.stack([G_(z(lo,9e9),'min')-p0,p0-G_(z(hi,-9e9),'max')],-1);s.HY=np.stack([G_(z(qL),'sum')/o1,G_(z(qS),'sum')/o1],-1).clip(0,1);s.hh=(s.uk%10**7)*hz;s.val=(s.uk>=0)&~(G_(gap.astype(float),'max')>0)
        hk=np.where(ok,np.arange(s.C)[:,None]*10**7+s.hr,-1);_,hv=np.unique(hk,return_inverse=True);hv=hv.reshape(hk.shape);g2=lambda a,f:getattr(pd.Series(a.ravel()).groupby(hv.ravel()),f)().values;q0=g2(c0,'first');s.calm=((g2(z(hi,-9e9),'max').clip(q0)-g2(z(lo,9e9),'min').clip(None,q0))<CALM)[hv]
        if hz>1: s.calm=(G_((~s.calm&ok).astype(float),'max')==0)[inv]
        tn=z(np.minimum(v/o0,50)/10);w=np.exp(-z(n)/288);sw=lambda a,t=jnp.float32:jnp.array(np.swapaxes(a,0,1),t);mt=np.zeros_like(tn);mr=np.zeros_like(tn);a=np.full(s.C,.02);b=np.full(s.C,1e-5);r=z(c-c0)   # one-day running means of turnover and of squared return, past only
        for t in range(s.N): mt[:,t]=a;mr[:,t]=b;o=ok[:,t];a=np.where(o,w[:,t]*a+(1-w[:,t])*tn[:,t]/np.maximum(n[:,t],1),a);b=np.where(o,w[:,t]*b+(1-w[:,t])*r[:,t]**2/np.maximum(n[:,t],1),b)
        mt=G_(mt,'first')[inv]   # held at its value before the hidden hour: volume inside it must not reach any model
        mt=mt.clip(1e-5);rat=z(o0/np.where(ok,oi,1),1.);s.F=sw(first,bool);s.Yt=sw(Y);s.Q=sw(np.where(ok,np.where(ok,oi,1)/o1[inv],1.))
        y=np.stack([z(qL),z(qS)],-1)/o0[...,None];s.Z=(sw(ok,bool),sw(c0/W),sw(z(c)/W),sw(z(lo/W,np.floor(c0/W)+9)),sw(z(hi/W,np.floor(c0/W)-9)),sw(rat),sw(tn),sw(z(n)),sw(mt*z(n)),sw(y))
        dn,up=z(c0-lo).clip(0),z(hi-c0).clip(0);ld=lambda a:np.log(np.maximum(a,2e-4))+5;nn=np.maximum(z(n),1);k=ok[...,None];now=[r*50,dn*50,up*50,ld(dn),ld(up),np.log(nn),np.log(np.sqrt(mr)+1e-5)+6,ld(dn/np.sqrt(nn)),ld(up/np.sqrt(nn)),np.log(mt+1e-5)/3+1]
        s.now=sw(np.stack(now,-1)*k);s.obs=sw(np.concatenate([np.stack([np.log(rat).clip(-1,1)*10,np.log(tn/nn+1e-5)/3+1],-1),np.sqrt(np.minimum(y,1))*10],-1)*k);s.hid=sw(np.stack([0*mt,np.log(mt+1e-5)/3+1,0*mt,0*mt],-1)*k);s.okj=sw(ok)[...,None]
    def hourly(s,R): return np.stack([np.bincount(s.inv.ravel(),(R[...,i]*s.ok).ravel(),len(s.uk)) for i in(0,1)],-1)
# ---------------- the layer
def init():
    z=lambda v:jnp.full((2,KN),v);return dict(k=z(0.),h=z(-7.),hv=z(-2.5),m=jnp.full(2,-3.),ga=jnp.zeros(2),gl=jnp.full(2,-7.),gd=jnp.full(2,2.),a=jnp.full(2,-4.),l=jnp.full(2,-2.),r1=jnp.zeros((2,2)),r2=jnp.full((2,2),-1.),kf=jnp.array(1.),ks=jnp.array(-1.))
def crossed(b0,lo,hi): return jnp.stack([jnp.clip((b0[:,None]-J+1)-lo[:,None],0,1),jnp.clip(hi[:,None]-(b0[:,None]+J),0,1)],1)
def ours(p,C,abl=''):
    K=jax.nn.softmax(p['k']@AB.T,-1)[None];hz,hv=sp(p['h']@AB.T)[None],sp(p['hv']@AB.T)[None];al=sp(p['ga'])*1e-3;dl=sp(p['gl']);cap=0. if abl=='nocap' else sp(p['gd']);q=jnp.exp(p['a'])
    def one(S,z,hid):
        M,g,E,Qh=S;ok,u0,u,lo,hi,rat,tn,n,mt,y=z;b0,b=jnp.floor(u0),jnp.floor(u);cr=M*crossed(b0,lo,hi);hit=cr.sum(-1);s=jnp.stack([b0+.5-lo,hi-b0-.5],1)*W
        E1=jnp.where(E>1e8,u0[:,None],E);dv=jnp.stack([jnp.clip(E1-lo[:,None],0),jnp.clip(hi[:,None]-E1,0)],1)*W/jnp.array([.01,.02]);speed=1. if abl=='nospeed' else 1+(jnp.exp(p['r2'])[None]*jnp.maximum(dv,1e-4)**sp(p['r1'])[None]).sum(-1)
        rate=1. if abl=='noadapt' else (al+g[...,0])/(al+g[...,1]);base=jnp.exp(p['m'])*speed;pi=base*rate;pi=pi/(1+pi**4)**.25;out=pi*hit;base=jnp.minimum(base,1.)*hit;M=M-pi[...,None]*cr
        if abl!='nocorrect' and not hid: near=jnp.exp(-jnp.clip((J+.5)[None,None]*W-s[...,None],0)/jnp.exp(p['l'])[:,None]);M=M*jnp.where(ok[:,None],(q+y)/(q+out),1.)[...,None]**(near*(hit>0)[...,None])
        M=M*jnp.exp(-(hz*n[:,None,None]+hv*(mt if hid else tn)[:,None,None]));tot=1.;Q=jnp.ones_like(Qh)
        if hid: Q=jnp.maximum(Qh-jax.nn.sigmoid(p['kf'])*out.sum(-1)-jax.nn.sigmoid(p['ks'])*((1-pi)*hit).sum(-1),.02*Qh);tot=Q[:,None,None]
        else: M=M*rat[:,None,None]
        d=(b-b0).astype(jnp.int32);i=jnp.stack([J[None]-d[:,None],J[None]+d[:,None]],1);M=jnp.where((i>=0)&(i<G),jnp.take_along_axis(M,jnp.clip(i,0,G-1),-1),0.);t=M.sum(-1,keepdims=True);M=jnp.where(t<tot,M+(tot-t)*K,M*tot/jnp.maximum(t,1e-9)) if abl!='fresh' else tot*K*jnp.ones_like(M);o3=ok[:,None,None]
        if not hid: g=jnp.where(o3,jnp.exp(-dl*n[:,None]-cap*base)[...,None]*(g+jnp.stack([y,base],-1)),g)
        k=jnp.exp(-n[:,None]/jnp.array([1.,6.]));E=jnp.where(ok[:,None],k*E1+(1-k)*u[:,None],E);Q=jnp.where(ok,Q,Qh);return (jnp.where(o3,M,S[0]),g,E,Q),(jnp.where(ok[:,None],out,0.),Q)
    def step(S,x): T,U=S;z,fi=x;U=pick(fi,T,U);U,(o,q)=one(U,z,True);T,_=one(T,z,False);return (T,U),(o,q)
    s0=(jnp.broadcast_to(K,(C,2,G)),jnp.zeros((C,2,2)),jnp.full((C,2),1e9),jnp.ones(C));return step,(s0,s0)
pick=lambda fi,T,U:jax.tree.map(lambda a,b:jnp.where(fi.reshape((-1,)+(1,)*(a.ndim-1)),a,b),T,U)
# ---------------- recurrent rivals: the hidden run is fed its own predictions in place of the liquidations
def rinit(name,key,nn=10,no=4,d=64):
    k=jax.random.split(key,12);ni=nn+no;p=dict(a=dense(k[0],nn+(0 if name=='nomem' else d),64),b=dense(k[1],64,64),c=dense(k[2],64,2,.01),s=dense(k[0],nn,2,.01))
    if name=='gru': p.update(z=dense(k[3],ni+d,d),r=dense(k[4],ni+d,d),h=dense(k[5],ni+d,d))
    if name=='ssm': p.update(i=dense(k[3],ni,d),l=[dict(a=jnp.linspace(1.,8.,d),b=dense(k[4+j],d,d),c=dense(k[6+j],d,d),g=dense(k[8+j],d,d)) for j in(0,1)])
    return p
def head(p,h,w): x=w if h is None else jnp.concatenate([h,w],-1);a=jax.nn.silu(ap(p['a'],x));a=a+jax.nn.silu(ap(p['b'],a));return jnp.exp(jnp.clip(ap(p['c'],a)+ap(p['s'],w)-6,-25,0))
def rival(p,name,C,d=64):
    if name=='gru':
        s=jnp.zeros((C,d));read=lambda s:s
        def upd(s,x): i=jnp.concatenate([x,s],-1);a,b=jax.nn.sigmoid(ap(p['z'],i)),jax.nn.sigmoid(ap(p['r'],i));return (1-a)*s+a*jnp.tanh(ap(p['h'],jnp.concatenate([x,b*s],-1)))
    elif name=='ssm':
        s=(jnp.zeros((C,d)),)*3;read=lambda s:s[2]
        def upd(s,x):
            u=ap(p['i'],x);hs=[]
            for j,l in enumerate(p['l']): a=jnp.exp(-jnp.exp(-l['a']));q=a*s[j]+ap(l['b'],norm(u))*(1-a);hs.append(q);u=u+jax.nn.sigmoid(ap(l['g'],q))*ap(l['c'],jax.nn.silu(q))
            return hs[0],hs[1],u
    else: s=jnp.zeros((C,1));read=lambda s:None;upd=lambda s,x:s
    def step(S,x): T,U=S;(w,ob,hx,k),fi=x;U=pick(fi,T,U);o=head(p,read(U),w)*k;h=hx.at[:,2:].set(jnp.sqrt(jnp.minimum(o,1)+1e-12)*10*k);return (upd(T,jnp.concatenate([w,ob],-1)),upd(U,jnp.concatenate([w,h],-1))),(o,o[...,0])
    return step,(s,s)
def d2(y,r): dev=lambda y,p:2*(y*np.log(np.maximum(y,1e-12)/np.maximum(p,1e-9))-(y-p)).sum();return 1-dev(y,r)/dev(y,np.full(len(y),y.mean()))
def table(D,R,a,b,thr=(.04,.07)):
    te=D.val&(D.hh>=a)&(D.hh<b);o={}
    for sd,nm in((0,'fall'),(1,'rise')):
        for x in thr:
            q=te&(D.HD[:,sd]<-x);y,r=D.HY[q,sd],np.minimum(R[q,sd],1);o[f'{nm}>{x}']=(int(q.sum()),round(float(d2(y,r)),3),round(float(r.sum()/max(y.sum(),1e-9)),2)) if q.sum()>1 else None
    return o
LR=dict(gru=.004,ssm=.004,nomem=.004,ours=.15);EPOCHS=dict(ours=2,gru=12,ssm=12,nomem=12)
def parts(D,name):
    n,_,abl=name.partition('-');return n,(D.Z if n=='ours' else (D.now,D.obs,D.hid,D.okj)),((lambda p:ours(p,D.C,abl)) if n=='ours' else (lambda p:rival(p,n,D.C)))
pad=lambda Z,a:Z[a:a+CH] if a+CH<=len(Z) else jnp.concatenate([Z[a:],jnp.zeros((a+CH-len(Z),)+Z.shape[1:],Z.dtype)])
def fit(D,name,mode,seed,T0,T1,lr=None,epochs=None,log=False):
    n,X,mk=parts(D,name);use=(D.hr>=T0)&(D.hr<T1)&D.ok&(D.calm if mode=='calm' else True);U=jnp.array(use.T,jnp.float32)[...,None];w=np.where(use.any(0))[0];st=list(range(w[0],w[-1]+1,CH));EP=epochs or EPOCHS[n];lr=lr or LR[n];key=jax.random.PRNGKey(seed)
    if n=='ours': p=init();p={k:v+(.3*jax.random.normal(jax.random.fold_in(key,i),v.shape) if seed and k in('k','h','hv','m','r1','r2') else 0) for i,(k,v) in enumerate(sorted(p.items()))};reg=lambda p:2e-3*sum((jnp.diff(p[k],axis=-1)**2).sum() for k in('k','h','hv'));lo=.004
    else: p=rinit(n,key);reg=lambda p:1e-5*sum((x**2).sum() for x in jax.tree.leaves(p));lo=1e-5
    def loss(p,S,X,F,Y,U,Q):
        S,(o,q)=jax.lax.scan(mk(p)[0],S,(X,F));l=(core.poisson(o,Y)*U).sum()+reg(p)
        if n=='ours': d=(q-Q)/.02;l=l+2e-4*((jnp.sqrt(1+d*d)-1)*U[...,0]).sum()   # open interest after the hidden hour, robust loss
        return l,S
    upd=core.adam(loss,**({} if n=='ours' else dict(b2=.99,clip=1.)));fw=jax.jit(lambda p,S,X,F:jax.lax.scan(mk(p)[0],S,(X,F)));m=jax.tree.map(jnp.zeros_like,p);u=m;k=0;tot=EP*len(st);sl=lambda a:jax.tree.map(lambda q:pad(q,a),X)
    for e in range(EP):
        S=mk(p)[1];wa=max(w[0]-CH,0);S,_=fw(p,S,sl(wa),pad(D.F,wa));L=0.
        for a in st: k+=1;p,m,u,l,S=upd(p,m,u,k,lr*min(1,k/20)*(.5+.5*np.cos(np.pi*k/tot))+lo,jax.lax.stop_gradient(S),sl(a),pad(D.F,a),pad(D.Yt,a),pad(U,a),pad(D.Q,a));L+=float(l)
        if log: print('  ',name,mode,seed,'epoch',e,round(L,3),flush=True)
    return jax.tree.map(np.asarray,p)
def predict(D,name,p):
    n,X,mk=parts(D,name);p=jax.tree.map(jnp.asarray,p);fw=jax.jit(lambda S,X,F:jax.lax.scan(mk(p)[0],S,(X,F)));S=mk(p)[1];R=[]
    for a in range(0,D.N,CH): S,(o,_)=fw(S,jax.tree.map(lambda q:pad(q,a),X),pad(D.F,a));R.append(np.asarray(o)[:min(CH,D.N-a)])
    return np.swapaxes(np.concatenate(R),0,1)
def save(D,R,T0,T1,path):
    HR=D.hourly(R);te=D.val&(D.hh>=T0)&(D.hh<T1);os.makedirs(os.path.dirname(path) or '.',exist_ok=True);np.savez_compressed(path,key=D.uk[te],pred=HR[te].astype(np.float32),y=D.HY[te].astype(np.float32),drop=D.HD[te].astype(np.float32));return table(D,HR,T0,T1)
if __name__=='__main__':
    f,F0,F1,S0,S1,name,mode,seed,out=sys.argv[1:10];op=[a.split('=',1) for a in sys.argv[10:]];o=dict(op);hz=int(o.get('hz',1));t=time.time();D=Data(f,hz);tag='_'.join([name]+([f'hz{hz}'] if hz>1 else [])+([f"lr{o['lr']}"] if 'lr' in o else [])+[mode,seed])
    p=fit(D,name,mode,int(seed),H(F0),H(F1),float(o['lr']) if 'lr' in o else None,int(o['ep']) if 'ep' in o else None,log='v' in o);os.makedirs(out,exist_ok=True);pickle.dump(p,open(f'{out}/{tag}.pkl','wb'));r=save(D,predict(D,name,p),H(S0),H(S1),f'{out}/{tag}.npz');print(tag,'numbers',sum(x.size for x in jax.tree.leaves(p)),*([] if 'quiet' in o else ['HIDDEN',r]),'| data 0 s, all %.0f s'%(time.time()-t),flush=True);del D
    for k,v in op:
        if k=='new': g,o2=v.split(':');E=Data(g,hz);r=save(E,predict(E,name,p),H(S0),H(S1),f'{o2}/{tag}.npz');print(tag,o2,*(['scored'] if 'quiet' in o else ['HIDDEN',r]),flush=True);del E
