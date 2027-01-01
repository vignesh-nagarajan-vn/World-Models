"""Stress-test scoring of saved models: the price path and the volume of the hour are given, its liquidations and open interest are not.
    stress.py STEPS.npz LO HI PRED_DIR OUT_DIR [--train STEPS_TRAIN.npz] [--only NAME,...] [--refill 0|1]

perp.py predicts each step of about five minutes from everything before it, liquidations earlier in the same hour included, and adds the steps up. A stress
test has no such information. Here every model keeps two states: one that follows what happened, and a copy made at the start of each hour that is fed the model's
own predicted liquidations and no change of open interest. The first must reproduce the saved predictions, which is checked. no-memory, trees and log-linear never
see the running hour's outcomes, so their saved scores stand. --refill 0: the layer adds nobody during a hidden hour (default 1, which keeps the total constant)."""
import sys,glob,os,pickle,numpy as np,jax,jax.numpy as jnp,core,rivals,perp
from core import Cfg
from rivals import ap,norm,hap
def opt(k,d): return sys.argv[sys.argv.index(k)+1] if k in sys.argv else d
f,LO,HI,pred,out=sys.argv[1:6];LO,HI=perp.H(LO),perp.H(HI);only=opt('--only','').split(',') if opt('--only','') else None;refill=int(opt('--refill',1));cfg=Cfg(nx=0,ne=0);D=perp.Data(f,cfg.W);C,N=D.C,D.N;names=list(np.load(f)['s']);tr=opt('--train','');old=list(np.load(tr)['s']) if tr else names
first=np.ones((C,N),bool);first[:,1:]=D.hr[:,1:]!=D.hr[:,:-1];F=jnp.array(first.T);okj=jnp.swapaxes(jnp.array(D.ok,jnp.float32),0,1)[...,None];past,now=D.past*okj,D.now*okj
te=D.val&(D.hh>=LO)&(D.hh<HI);pick=lambda fi,T,U:jax.tree.map(lambda a,b:jnp.where(fi.reshape((-1,)+(1,)*(a.ndim-1)),a,b),T,U);own=lambda x,o,k:x.at[...,1].set(0.).at[...,7:9].set(jnp.sqrt(jnp.minimum(o,1))*10*k)
def ours(p,name):
    c=Cfg(flags=tuple(a for a in ('rush',)+tuple(name.split('-')[1:]) if not(a=='rush' and 'norush' in name)),nx=0,ne=0);p=dict(p);p['c']=jnp.array(np.stack([np.asarray(p['c'])[old.index(q)] if q in old else np.zeros(2) for q in names]));p['e']=jnp.zeros((C,1));g=core.cell(p,c)
    def step(S,q):
        T,U=S;z,fi=q;U=pick(fi,T,U);T2,o=g(T,z);zz=z[:5]+(jnp.ones_like(z[5]),)+z[6:9];_,ou=g(U,zz+(0*z[9],));U2,_=g(U,zz+(ou,));return (T2,U2),(o,ou)
    return step,core.start(p,c,C),D.Z
def recurrent(p,name):
    if name=='gru':
        s=jnp.zeros((C,64));read=lambda s:s
        def upd(s,x): i=jnp.concatenate([x,s],-1);a,b=jax.nn.sigmoid(ap(p['z'],i)),jax.nn.sigmoid(ap(p['r'],i));return (1-a)*s+a*jnp.tanh(ap(p['h'],jnp.concatenate([x,b*s],-1)))
    if name=='ssm':
        s=(jnp.zeros((C,64)),)*3;read=lambda s:s[2]
        def upd(s,x):
            u=ap(p['i'],x);hs=[]
            for j,l in enumerate(p['l']): a=jnp.exp(-jnp.exp(-l['a']));q=a*s[j]+ap(l['b'],norm(u))*(1-a);hs.append(q);u=u+jax.nn.sigmoid(ap(l['g'],q))*ap(l['c'],jax.nn.silu(q))
            return hs[0],hs[1],u
    if name=='preisach':
        s=(jnp.zeros((C,4)),jnp.zeros((C,4,24)));read=lambda s:ap(p['o'],s[1].reshape(C,96))
        def upd(s,x):
            w,r=s;w1=.999*w+ap(p['wk'],x);on=p['on'];of=on-jax.nn.softplus(p['gap']);return w1,jnp.clip(r+jax.nn.sigmoid(8*(w1[...,None]-on))-jax.nn.sigmoid(8*(of-w1[...,None])),0,1)
    pr=lambda s,w:hap(p['hd'],jnp.concatenate([read(s),w],-1),w)
    def step(S,q): T,U=S;(x,w,k),fi=q;U=pick(fi,T,U);o,ou=pr(T,w),pr(U,w);return (upd(T,x),upd(U,own(x,ou,k))),(o,ou)
    return step,s,(past,now,okj)
def attention(p,name,B=192):
    """only the hours with a move above 2% are rolled, each from its own window of 256 past steps"""
    big=te&((D.HD<-.02).any(1));c,t=np.where(first&D.ok&big[D.inv]);K=12;X,Nw,ok=np.asarray(past),np.asarray(now),np.asarray(okj);hid=np.zeros((C,N,2),np.float32);X0=np.concatenate([np.zeros((256,)+X.shape[1:],X.dtype),X]);st=jax.jit(lambda s,x,w:rivals.predict(name,p,s,x,w)[0]);chk=np.zeros((C,N,2),np.float32)
    for a in range(0,len(c),B):
        cc,tt=c[a:a+B],t[a:a+B];pad=B-len(cc);cc,tt=np.pad(cc,(0,pad)),np.pad(tt,(0,pad));ix=tt[None]+np.arange(-256,0)[:,None];s=jnp.array(X0[ix+256,cc[None]]);jx=np.minimum(tt[None]+np.arange(K)[:,None],N-1);same=(tt[None]+np.arange(K)[:,None]<N)&(D.hr[cc[None],jx]==D.hr[cc,tt][None])&D.ok[cc[None],jx];x=jnp.array(X[jx,cc[None]]*same[...,None]);w=jnp.array(Nw[jx,cc[None]]);k=jnp.array(ok[jx,cc[None]]*same[...,None]);r=np.asarray(st(s,x,w));m=same[:,:B-pad];chk[np.broadcast_to(cc[None],jx.shape)[:,:B-pad][m],jx[:,:B-pad][m]]=r[:,:B-pad][m]
        xx=x*0
        for j in range(K): o=st(s,xx,w)[j];xx=xx.at[j].set(own(x[j],o,k[j]));hid[cc[:B-pad][m[j]],jx[j,:B-pad][m[j]]]=np.asarray(o)[:B-pad][m[j]]
    return chk,hid
if __name__=='__main__':
    os.makedirs(out,exist_ok=True)
    for q in sorted(glob.glob(pred+'/*.npz')):
        tag=os.path.basename(q)[:-4];name,mode,seed=tag.rsplit('_',2);z=np.load(q)
        if only and name not in only: continue
        h=z['pred'] if name in('nomem','gbm','loglinear') else None
        if h is None:
            p=jax.tree.map(jnp.array,pickle.load(open((pred if not tr else opt('--params',pred))+f'/{tag}.pkl','rb')))
            if name in('transformer','fpa'): o,ou=attention(p,name)
            else:
                step,s,X=(ours if name.startswith('fragility') else recurrent)(p,name);_,(o,ou)=jax.lax.scan(jax.jit(step),(s,s),(X,F));o,ou=(np.swapaxes(np.asarray(a),0,1) for a in(o,ou))
            o=D.hourly(o)[te];ou=np.stack([np.bincount(D.inv.ravel(),(ou[...,i]*D.ok).ravel(),len(D.uk)) for i in(0,1)],-1)[te] if name.startswith('fragility') or True else ou   # the hidden total stays at its value at the start of the hour
            h=ou.astype(np.float32);g=(z['drop']<-.02).any(1);er=np.abs(np.minimum(o,1)-np.minimum(z['pred'],1))[g].max();assert (D.uk[te]==z['key']).all()
        else: er=0.
        np.savez_compressed(f'{out}/{tag}.npz',key=z['key'],pred=h,y=z['y'],drop=z['drop']);r=[]
        for sd,x in((0,.04),(0,.07),(1,.04)): g=z['drop'][:,sd]<-x;y=z['y'][g,sd].astype(float);r+=[core.d2(y,np.minimum(z['pred'][g,sd],1)),core.d2(y,np.minimum(h[g,sd],1)),np.minimum(h[g,sd],1).sum()/y.sum()]
        print(f'{tag:34s} reproduces {er:.1e} | fall>4 %.3f -> %.3f (%.2f) | >7 %.3f -> %.3f (%.2f) | rise>4 %.3f -> %.3f (%.2f)'%tuple(r),flush=True)
