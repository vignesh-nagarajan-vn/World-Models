"""Attention rivals with the running hour hidden: a transformer and First Passage Attention (Liu 2026, arXiv:2610.22714, reimplemented). Two streams share the weights.
F tokens hold everything seen. H tokens hold the running hour as a stress test sees it: the price path only. An H token looks at F tokens from before its hour
and at H tokens of its hour, and a step is predicted from the token just before it, so nothing of the running hour but the price is ever used.

  python3 hidden_attn.py STEPS.npz FIT_FROM FIT_TO SCORE_FROM SCORE_TO transformer|fpa calm|all SEED OUT_DIR [new=STEPS.npz:OUT_DIR ...] [lr=X] [ep=N]
Context: 256 steps. Two layers, four heads, width 64."""
import sys,os,time,pickle,numpy as np,jax,jax.numpy as jnp
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)));import core
from hidden import Data,H,save
from rivals import dense,ap,norm
CTX,B=256,int(os.environ.get('AB',128))
def init(name,key,nin,nnow,d=64):
    k=jax.random.split(key,14);return dict(a=dense(k[0],nnow+d,64),b=dense(k[1],64,64),c=dense(k[2],64,2,.01),s=dense(k[0],nnow,2,.01),i=dense(k[3],nin,d),hid=jnp.zeros(d),l=[dict(q=dense(k[4+j],d,3*d),o=dense(k[6+j],d,d),f=dense(k[8+j],d,2*d),g=dense(k[10+j],2*d,d),rel=jnp.zeros((4,10)),wk=dense(k[12+j],d,12,.1),be=jnp.zeros(4)) for j in(0,1)])
def run(name,p,S,now,obs,hob,okj,first):
    """S: last CTX rows of every input, and the second layer's input at the context tokens, kept from the chunk before (Transformer-XL). Returns predictions [T,C,2] and the new S."""
    raw,cF,cH=S;A=[jnp.concatenate([s,x]) for s,x in zip(raw,(now,obs,hob,okj,first))];new=[a[-CTX:] for a in A];T=len(now);Nw,ob,ho,ok,fi=[a[:-1] for a in A];n=len(Nw);K=CTX-1
    uF=ap(p['i'],jnp.concatenate([Nw,ob],-1)*ok).swapaxes(0,1);uH=(ap(p['i'],jnp.concatenate([Nw,ho],-1)*ok)+p['hid']).swapaxes(0,1);C,_,d=uF.shape;nh=4;dh=d//nh;ix=jnp.arange(n)
    st=jax.lax.cummax(jnp.where(fi.T,ix[None],0),1)                                   # first step of the hour each token belongs to
    dist=ix[K:,None]-ix[None];vis=(dist>=0)&(dist<CTX)&ok[:,:,0].T[:,None,:].astype(bool);old=ix[None,None]<st[:,K:,None];visH1,visH2=vis&old,vis&~old;rb=jnp.clip(jnp.floor(jnp.log2(jnp.maximum(dist,1).astype(jnp.float32))),0,9).astype(int)
    @jax.checkpoint
    def layer(l,uF,uH):                                                               # queries: the T new tokens. keys: context and new tokens
        sp=lambda u:jnp.split(ap(l['q'],norm(u)).reshape(C,n,nh,3*dh),3,-1);(qF,kF,vF),(qH,kH,vH)=sp(uF),sp(uH);bias=l['rel'][:,rb][None]
        lg=lambda q,k:jnp.einsum('cthd,cshd->chts',q[:,K:],k)/np.sqrt(dh)+bias;FF,HF,HH=lg(qF,kF),lg(qH,kF),lg(qH,kH)
        if name=='fpa':
            w=lambda u:jnp.split(ap(l['wk'],norm(u)),3,-1);(dF,gF,hF),(dH,gH,hH)=w(uF),w(uH);WF=jnp.cumsum(dF,1);cu=jnp.cumsum(dH,1);prev=lambda c:jnp.take_along_axis(jnp.concatenate([jnp.zeros((C,1,nh)),c],1),st[...,None],1);WH=prev(WF)+cu-prev(cu);pF,sF,pH,sH=WF+gF,WF+hF,WH+gH,WH+hH
            def f(c,t):                                                               # lowest point of the walk since each key was written
                cf,ch=c;ch=jnp.where(fi.T[:,t][:,None,None],cf,ch);cf=jnp.minimum(cf,pF[:,t][:,None]).at[:,t].set(1e6);ch=jnp.minimum(ch,pH[:,t][:,None]).at[:,t].set(1e6);return cf,ch
            big=jnp.full((C,n,nh),1e6);c,_=jax.lax.scan(lambda c,t:(f(c,t),None),(big,big),ix[:K]);_,(mF,mH)=jax.lax.scan(lambda c,t:(f(c,t),)*2,c,ix[K:]);be=jax.nn.softplus(l['be']);pen=lambda m,s:(be*jnp.minimum(0,m.swapaxes(0,1)-s[:,None])).transpose(0,3,1,2);FF=FF+pen(mF,sF);HF=HF+pen(mH,sF);HH=HH+pen(mH,sH)
        m=lambda a,v:jnp.where(v[:,None],a,-1e9);aF=jax.nn.softmax(m(FF,vis),-1);aH=jax.nn.softmax(jnp.concatenate([m(HF,visH1),m(HH,visH2)],-1),-1)
        up=lambda u,x:(lambda z:z+ap(l['g'],jax.nn.silu(ap(l['f'],norm(z)))))(u[:,K:]+ap(l['o'],x.reshape(C,T,d)));return up(uF,jnp.einsum('chts,cshd->cthd',aF,vF)),up(uH,jnp.einsum('chts,cshd->cthd',aH,jnp.concatenate([vF,vH],1)))
    a,b=layer(p['l'][0],uF,uH);uF,uH=jnp.concatenate([cF,a],1),jnp.concatenate([cH,b],1);keep=(uF[:,-K:],uH[:,-K:]);F,Hh=layer(p['l'][1],uF,uH)
    h=jnp.where(first[...,None],F.swapaxes(0,1),Hh.swapaxes(0,1));x=jnp.concatenate([h,now],-1);a=jax.nn.silu(ap(p['a'],x));a=a+jax.nn.silu(ap(p['b'],a));return jnp.exp(jnp.clip(ap(p['c'],a)+ap(p['s'],now)-6,-25,0))*okj,(new,)+keep
def inputs(D): return (D.now,D.obs,D.hid,D.okj,D.F)
def zero(D,d=64): return [jnp.zeros((CTX,)+x.shape[1:],x.dtype) for x in inputs(D)],jnp.zeros((D.C,CTX-1,d)),jnp.zeros((D.C,CTX-1,d))
def pad(Z,a): return Z[a:a+B] if a+B<=len(Z) else jnp.concatenate([Z[a:],jnp.zeros((a+B-len(Z),)+Z.shape[1:],Z.dtype)])
def whole(name,p,D):
    fw=jax.jit(lambda p,S,X:run(name,p,S,*X));S=zero(D);R=[]
    for a in range(0,D.N,B): r,S=fw(p,S,[pad(x,a) for x in inputs(D)]);R.append(np.asarray(r)[:min(B,D.N-a)])
    return np.swapaxes(np.concatenate(R),0,1)
if __name__=='__main__':
    f,F0,F1,S0,S1,name,mode,seed,out=sys.argv[1:10];op=[a.split('=',1) for a in sys.argv[10:]];o=dict(op);EP=int(o.get('ep',4));lr=float(o.get('lr',1e-3));t0=time.time();D=Data(f);T0,T1=H(F0),H(F1);X=inputs(D);use=(D.hr>=T0)&(D.hr<T1)&D.ok&(D.calm if mode=='calm' else True);U=jnp.array(use.T,jnp.float32)[...,None];w=np.where(use.any(0))[0];st=list(range(w[0],w[-1]+1,B));p=init(name,jax.random.PRNGKey(int(seed)),X[0].shape[-1]+X[1].shape[-1],X[0].shape[-1])
    def loss(p,S,X,Y,U): r,S=run(name,p,S,*X);return (core.poisson(r,Y)*U).sum()+1e-5*sum((x**2).sum() for x in jax.tree.leaves(p)),S
    upd=core.adam(loss,b2=.99,clip=1.);m=jax.tree.map(jnp.zeros_like,p);u=m;k=0;tot=EP*len(st)
    for e in range(EP):
        S=zero(D);L=0.
        for a in st: k+=1;p,m,u,l,S=upd(p,m,u,k,lr*min(1,k/40)*(.5+.5*np.cos(np.pi*k/tot))+1e-5,S,[pad(x,a) for x in X],pad(D.Yt,a),pad(U,a));L+=float(l)
        if 'v' in o: print('  epoch',e,round(L,3),'%.0f s'%(time.time()-t0),flush=True)
    tag='_'.join([name]+([f"lr{o['lr']}"] if 'lr' in o else [])+[mode,seed]);p=jax.tree.map(np.asarray,p);os.makedirs(out,exist_ok=True);pickle.dump(p,open(f'{out}/{tag}.pkl','wb'));r=save(D,whole(name,p,D),H(S0),H(S1),f'{out}/{tag}.npz');print(tag,'numbers',sum(x.size for x in jax.tree.leaves(p)),*([] if 'quiet' in o else ['HIDDEN',r]),'| data 0 s, all %.0f s'%(time.time()-t0),flush=True)
    for k,v in op:
        if k=='new': g,o2=v.split(':');E=Data(g);r=save(E,whole(name,p,E),H(S0),H(S1),f'{o2}/{tag}.npz');print(tag,o2,*(['scored'] if 'quiet' in o else ['HIDDEN',r]),flush=True);del E
