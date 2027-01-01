"""Sequence-model rivals, same inputs and loss as the fragility memory.   rivals.fit(D, name, use, val_from_hour, seed, quick)

Each model keeps a state from past steps (return, change of open interest, turnover, past liquidations, volatility) and predicts the share
liquidated in the current step from that state and the step itself (its price range and speed), through a two-layer head with a log link.
  nomem        no state at all: the head sees only the current step
  gru          gated recurrent unit, width 64
  ssm          two layers of diagonal linear recurrences with gated mixing (the S5 / LRU family), width 64
  transformer  two causal layers, four heads, window 256 steps, learned relative-position bias
  preisach     bank of 96 relays with learned on and off levels on a learned walk, reimplemented from Frydrych (2026)
  fpa          attention whose keys die when a learned walk dips below their level, reimplemented from Liu (2026), stack form with offsets
Learning rate (1e-3, 4e-3, 1.5e-2) and stopping epoch are chosen on the last 45 days of the fit period (calm hours only when the model is trained on calm hours).
With a given learning rate (`perp.py --lr`), the model is refitted on the whole fit period and the last epoch is used, as for the fragility memory."""
import numpy as np,jax,jax.numpy as jnp,core
CTX=256
def dense(k,a,b,s=1.): return dict(w=jax.random.normal(k,(a,b))*s/np.sqrt(a),b=jnp.zeros(b))
ap=lambda l,x:x@l['w']+l['b']
def head(k,a): k=jax.random.split(k,3);return dict(a=dense(k[0],a,64),b=dense(k[1],64,64),c=dense(k[2],64,2,.01),s=dense(k[0],9,2,.01))
def hap(p,x,now): h=jax.nn.silu(ap(p['a'],x));h=h+jax.nn.silu(ap(p['b'],h));return jnp.exp(jnp.clip(ap(p['c'],h)+ap(p['s'],now)-6,-25,0))
def init(name,key,nin,nnow,d=64):
    k=jax.random.split(key,12);p=dict(hd=head(k[0],nnow+(0 if name=='nomem' else d)))
    if name=='gru': p.update(z=dense(k[1],nin+d,d),r=dense(k[2],nin+d,d),h=dense(k[3],nin+d,d))
    if name=='ssm': p.update(i=dense(k[1],nin,d),l=[dict(a=jnp.linspace(1.,8.,d),b=dense(k[2+j],d,d),c=dense(k[4+j],d,d),g=dense(k[6+j],d,d)) for j in(0,1)])
    if name in('transformer','fpa'): p.update(i=dense(k[1],nin,d),l=[dict(q=dense(k[2+j],d,3*d),o=dense(k[4+j],d,d),f=dense(k[6+j],d,2*d),g=dense(k[8+j],2*d,d),rel=jnp.zeros((4,10)),wk=dense(k[10],d,12,.1),be=jnp.zeros(4)) for j in(0,1)])
    if name=='preisach': p.update(wk=dense(k[1],nin,4,.1),on=jax.random.normal(k[2],(4,24)),gap=jnp.zeros((4,24)),o=dense(k[3],96,d))
    return p
def s0(name,C,d=64):
    if name=='gru': return jnp.zeros((C,d))
    if name=='ssm': return jnp.zeros((2,C,d))
    if name in('transformer','fpa'): return jnp.zeros((CTX,C,9))
    if name=='preisach': return (jnp.zeros((C,4)),jnp.zeros((C,4,24)))
    return 0.
def norm(x): return (x-x.mean(-1,keepdims=True))/jnp.sqrt(x.var(-1,keepdims=True)+1e-3)
def states(name,p,s,X):
    """state available before each step, and the carried state. X [T,C,nin] is what each step adds afterwards."""
    if name=='nomem': return None,s
    if name=='gru':
        def f(h,x): i=jnp.concatenate([x,h],-1);z,r=jax.nn.sigmoid(ap(p['z'],i)),jax.nn.sigmoid(ap(p['r'],i));return (1-z)*h+z*jnp.tanh(ap(p['h'],jnp.concatenate([x,r*h],-1))),h
        s,H=jax.lax.scan(f,s,X);return H,s
    if name=='ssm':
        u=ap(p['i'],X);ns=[]
        for j,l in enumerate(p['l']):
            a=jnp.exp(-jnp.exp(-l['a']));b=ap(l['b'],norm(u))*(1-a);_,h=jax.lax.scan(lambda h,x:(a*h+x,a*h+x),s[j],b);ns.append(h[-1]);u=u+jax.nn.sigmoid(ap(l['g'],h))*ap(l['c'],jax.nn.silu(h))
        prev=jnp.concatenate([u[:1]*0,u[:-1]]);return prev,jnp.stack(ns)
    if name=='preisach':
        w0,r0=s
        def f(c,x):
            w,r=c;w1=.999*w+ap(p['wk'],x);on=p['on'];of=on-jax.nn.softplus(p['gap']);r1=jnp.clip(r+jax.nn.sigmoid(8*(w1[...,None]-on))-jax.nn.sigmoid(8*(of-w1[...,None])),0,1);return (w1,r1),r
        s,R=jax.lax.scan(f,s,X);return ap(p['o'],R.reshape(R.shape[:2]+(96,))),s
    A0=jnp.concatenate([s,X]);A=A0[:-1];T=len(X);n=len(A);K=CTX-1   # step t is predicted from the output at step t-1, so it never sees itself
    u=ap(p['i'],A).swapaxes(0,1);C,_,d=u.shape;nh=4;dh=d//nh;dist=jnp.arange(K,n)[:,None]-jnp.arange(n)[None];vis=(dist>=0)&(dist<CTX);ix=jnp.clip(jnp.floor(jnp.log2(jnp.maximum(dist,1).astype(jnp.float32))),0,9).astype(int)
    for l in p['l']:
        q,k,v=jnp.split(ap(l['q'],norm(u)).reshape(C,n,nh,3*dh),3,-1);bias=l['rel'][:,ix]
        if name=='fpa':
            dl,g,h=jnp.split(ap(l['wk'],norm(u)),3,-1);Wk=jnp.cumsum(dl,1);phi=(Wk+g);psi=Wk+h;rev=-jax.lax.cummax(-phi[:,:K][:,::-1],1)[:,::-1]  # min over steps s..K-1
            nx=jnp.concatenate([rev[:,1:],jnp.full((C,1,nh),1e6)],1);fw=-jax.lax.cummax(-phi[:,K:],1)
            m=jnp.minimum(nx[:,None,:],fw[:,:,None])  # keys in the context: lowest walk over (s,t]
            ph=phi[:,K:]
            i=jnp.arange(T)
            def rowf(c,j): c=jnp.minimum(c,ph[:,j][:,None]).at[:,j].set(1e6);return c,c
            _,inn=jax.lax.scan(rowf,jnp.full((C,T,nh),1e6),i);mm=jnp.concatenate([m,inn.swapaxes(0,1)],2);bias=bias[None]+(jax.nn.softplus(l['be'])*jnp.minimum(0,mm-psi[:,None])).transpose(0,3,1,2)
        else: bias=bias[None]
        lo=jnp.einsum('cthd,cshd->chts',q[:,K:],k)/np.sqrt(dh)+bias;a=jax.nn.softmax(jnp.where(vis,lo,-1e9),-1);new=ap(l['o'],jnp.einsum('chts,cshd->cthd',a,v).reshape(C,T,d));z=u[:,K:]+new;z=z+ap(l['g'],jax.nn.silu(ap(l['f'],norm(z))));u=jnp.concatenate([u[:,:K],z],1)
    return u[:,K:].swapaxes(0,1),A0[-CTX:]
def predict(name,p,s,X,now):
    H,s=states(name,p,s,X);return hap(p['hd'],now if H is None else jnp.concatenate([H,now],-1),now),s
def fit(D,name,use,vh,seed,quick=False,lr=None):
    if lr: vh=10**9   # refit: the learning rate is known, so nothing is held out and the last epoch is used
    B=256 if name in("transformer","fpa") else 1024;lr_fixed=bool(lr)
    isv=D.hr>=vh;Ut=jnp.array(np.swapaxes(use&~isv[...,None],0,1),jnp.float32);Uv=np.swapaxes(use&isv[...,None],0,1);w=np.where(use.any((0,2)))[0];a0,a1=w[0],w[-1]+1;st=list(range(a0,a1,B));warm=max(a0-B,0);X,Nw=D.past,D.now;best=None;log=[]
    def loss(p,s,X,N,Y,U): r,s=predict(name,p,s,X,N);return (core.poisson(r,Y)*U).sum()+1e-5*sum((x**2).sum() for x in jax.tree.leaves(p)),s
    upd=core.adam(loss,b2=.99,clip=1.);fw=jax.jit(lambda p,s,X,N:predict(name,p,s,X,N));pad=lambda Z,a:Z[a:a+B] if a+B<=len(Z) else jnp.concatenate([Z[a:],jnp.zeros((a+B-len(Z),)+Z.shape[1:])])
    ok=jnp.swapaxes(jnp.array(D.ok,jnp.float32),0,1)[...,None];X=X*ok;Nw=Nw*ok
    for lr in((lr,) if lr else (3e-3,) if quick else (1e-3,4e-3,1.5e-2) if B==1024 else (1e-3,4e-3)):
        p=init(name,jax.random.PRNGKey(seed),X.shape[-1],Nw.shape[-1]);m=jax.tree.map(jnp.zeros_like,p);u=m;k=0;EP=4 if quick else 20 if B==1024 else 6;tot=EP*len(st)
        for e in range(EP):
            s=s0(name,D.C);_,s=fw(p,s,pad(X,warm),pad(Nw,warm));V=0.
            for a in st: k+=1;p,m,u,l,s2=upd(p,m,u,k,lr*min(1,k/40)*(.5+.5*np.cos(np.pi*k/tot))+1e-5,jax.lax.stop_gradient(s),pad(X,a),pad(Nw,a),pad(D.Yt,a),pad(Ut,a));s=s2
            if lr_fixed: best=(0.,jax.tree.map(np.asarray,p),lr,e);continue
            s=s0(name,D.C);_,s=fw(p,s,pad(X,warm),pad(Nw,warm))
            for a in st:
                r,s=fw(p,s,pad(X,a),pad(Nw,a));uu=Uv[a:a+B]
                if uu.any(): V+=float((np.asarray(core.poisson(r,pad(D.Yt,a)))[:len(uu)]*uu).sum())
            log.append((lr,e,round(V,4)))
            if np.isfinite(V) and (lr_fixed or best is None or V<best[0]): best=(V,jax.tree.map(np.asarray,p),lr,e)
    p=best[1];s=s0(name,D.C);R=[]
    for a in range(0,D.N,B): r,s=fw(p,s,pad(X,a),pad(Nw,a));R.append(np.asarray(r)[:min(B,D.N-a)])
    return p,np.swapaxes(np.concatenate(R),0,1),dict(val=best[0],lr=best[2],epoch=best[3],log=log)
