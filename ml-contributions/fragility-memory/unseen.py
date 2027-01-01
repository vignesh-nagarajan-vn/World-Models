"""Contracts no model was trained on: apply saved parameters to Binance's quarterly futures.   unseen.py STEPS_Q.npz SPLIT RUN_DIR OUT_DIR

Every market offset is set to zero, so the prediction comes from the shared law and the contract's own past. Sequence rivals have no offsets."""
import sys,glob,os,json,pickle,numpy as np,jax,jax.numpy as jnp,core,rivals
from perp import Data,SPLITS,table;from core import Cfg
f,split,runs,out=sys.argv[1:5];D=Data(f,Cfg().W);_,T1,T2=SPLITS[split];os.makedirs(out,exist_ok=True);te=D.val&(D.hh>=T1)&(D.hh<T2);B=1024
for g in sorted(glob.glob(runs+'/*.pkl')):
    tag=os.path.basename(g)[:-4];model,mode,seed=tag.rsplit('_',2);p=jax.tree.map(jnp.array,pickle.load(open(g,'rb')))
    if model.startswith('fragility'):
        fl=tuple(model.split('-')[1:]);cfg=Cfg(flags=tuple(x for x in('rush',)+fl if not('norush' in fl and x=='rush')),nx=0,ne=0);p['c']=jnp.zeros((D.C,2));p['e']=jnp.zeros((D.C,p['e'].shape[1]));_,o=jax.jit(lambda p,Z:core.run(p,cfg,core.start(p,cfg,D.C),Z))(p,D.Z);R=np.swapaxes(np.asarray(o),0,1)
    else:
        b=256 if model in('transformer','fpa') else B;ok=jnp.array(D.ok.T,jnp.float32)[...,None];X,N=D.past*ok,D.now*ok;s=rivals.s0(model,D.C);pad=lambda Z,a:Z[a:a+b] if a+b<=len(Z) else jnp.concatenate([Z[a:],jnp.zeros((a+b-len(Z),)+Z.shape[1:])]);fw=jax.jit(lambda p,s,X,N:rivals.predict(model,p,s,X,N));R=[]
        for a in range(0,D.N,b): r,s=fw(p,s,pad(X,a),pad(N,a));R.append(np.asarray(r)[:min(b,D.N-a)])
        R=np.swapaxes(np.concatenate(R),0,1)
    HR=D.hourly(R);tab=table(D,HR,T1,T2);json.dump(dict(model=model,mode=mode,seed=int(seed),split=split,contracts=int(D.C),table=tab),open(f'{out}/{tag}.json','w'),indent=1);np.savez_compressed(f'{out}/{tag}.npz',key=D.uk[te],pred=HR[te].astype(np.float32),y=D.HY[te].astype(np.float32),drop=D.HD[te].astype(np.float32));print(tag,{k:(v['n'],round(v['d2'],3),round(v['ratio'],2)) for k,v in tab.items() if 'long' in k},flush=True)
