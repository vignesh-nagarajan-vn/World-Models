"""Seconds for one training run (one setting, one training set) of each method for exact cascades, compiled first, nothing else running.   python timing.py OUT"""
import sys,json,time
import discrete as D,discrete2 as X,jax,numpy as np
S=D.data(jax.random.PRNGKey(123),500,.01,1.);R={}
for k,m in dict(exact='exact shock residual',smoothed='smoothed',smoothedshock='smoothed, shock loss',st='straight-through',es='evolution strategies').items():
    f=lambda s:jax.block_until_ready(X.train(jax.random.PRNGKey(s),S,m,.01,1e-3,.1));f(0);t=[]
    for s in(1,2,3): a=time.time();f(s);t.append(time.time()-a)
    R[k]=float(np.median(t));print(m,round(R[k],2),'s',flush=True)
json.dump(R,open(sys.argv[1],'w'),indent=1)
