"""Second test: models already fitted for the first test, applied unchanged to the hole.   hole_test.py STEPS_TEST.npz STEPS_HOLE.npz seen|unseen RUN_DIR OUT_DIR
Scores 2024-03-10 to 2024-06-08. Market offsets come from the fitted models by contract name (seen) or are zero (unseen). No parameter is changed."""
import sys,glob,os,json,pickle,numpy as np,jax,jax.numpy as jnp,core,rivals
from perp import Data,table,H;from core import Cfg
ft,f,kind,runs,out=sys.argv[1:6];D=Data(f,Cfg().W);T1,T2=H('2024-03-10'),H('2024-06-09');os.makedirs(out,exist_ok=True);te=D.val&(D.hh>=T1)&(D.hh<T2);old=list(np.load(ft)['s']);ix=[old.index(x) if kind=='seen' else -1 for x in np.load(f)['s']]
def save(tag,model,mode,seed,HR): json.dump(dict(model=model,mode=mode,seed=int(seed),split='hole',contracts=int(D.C),table=table(D,HR,T1,T2)),open(f'{out}/{tag}.json','w'),indent=1);np.savez_compressed(f'{out}/{tag}.npz',key=D.uk[te],pred=HR[te].astype(np.float32),y=D.HY[te].astype(np.float32),drop=D.HD[te].astype(np.float32));print(tag,{k:(v['n'],round(v['d2'],3),round(v['ratio'],2)) for k,v in table(D,HR,T1,T2).items() if '4' in k},flush=True)
for g in sorted(glob.glob(runs+'/*.pkl')):
    tag=os.path.basename(g)[:-4];model,mode,seed=tag.rsplit('_',2)
    if os.path.exists(f'{out}/{tag}.npz'): continue
    p=jax.tree.map(jnp.array,pickle.load(open(g,'rb')))
    if model.startswith('fragility'):
        fl=tuple(model.split('-')[1:]);cfg=Cfg(flags=tuple(x for x in('rush',)+fl if not('norush' in fl and x=='rush')),nx=0,ne=0);c=np.vstack([np.asarray(p['c']),np.zeros((1,2))]);p['c']=jnp.array(c[ix]);p['e']=jnp.zeros((D.C,p['e'].shape[1]));R=np.swapaxes(np.asarray(jax.jit(lambda p,Z:core.run(p,cfg,core.start(p,cfg,D.C),Z))(p,D.Z)[1]),0,1)
    else:
        b=256 if model in('transformer','fpa') else 1024;ok=jnp.array(D.ok.T,jnp.float32)[...,None];X,N=D.past*ok,D.now*ok;s=rivals.s0(model,D.C);pad=lambda Z,a:Z[a:a+b] if a+b<=len(Z) else jnp.concatenate([Z[a:],jnp.zeros((a+b-len(Z),)+Z.shape[1:])]);fw=jax.jit(lambda p,s,X,N:rivals.predict(model,p,s,X,N));R=[]
        for a in range(0,D.N,b): r,s=fw(p,s,pad(X,a),pad(N,a));R.append(np.asarray(r)[:min(b,D.N-a)])
        R=np.swapaxes(np.concatenate(R),0,1)
    save(tag,model,mode,seed,D.hourly(R))
