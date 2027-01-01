"""The RE of Theorem 6 for every grid cell, computed from the true system before any test result was read.  python relative_efficiency.py OUT

The scalar parameter is a common relative change of one output of the unknown behaviour. RE is the ratio of asymptotic variances, plain absolute
error over shock matching; the geometric mean runs over behaviour outputs and observed outcomes. Contexts come from seeds no run uses.
"""
import sys,json,os
os.environ.setdefault('XLA_FLAGS','--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1')
import jax,jax.numpy as jnp,numpy as np
from domains import DOMAINS,roll
R={}
for d in('spiral','firesale','contagion','switch','reservoirs'):
    D=DOMAINS[d]
    for l in D.levels:
        x=D.sample(jax.random.PRNGKey(777),4000,l);B=D.behave_true(D.inputs(x))
        s=np.array(jax.vmap(lambda B,x:jax.jvp(lambda c:roll(D,B,x,c),(0.,),(1.,))[1])(B,x),float);v=[]
        for k in range(B.shape[-1]):
            a=np.array(jax.vmap(lambda B,x:jax.jvp(lambda g:roll(D,B.at[...,k].multiply(1+g),x),(0.,),(1.,))[1])(B,x),float);r=a/(s+1e-12);v+=list(np.log((a**2).mean(0)*(r**2).mean(0)/((s*r*r).mean(0))**2))
        R[f'{d}_{l}']=dict(re=float(np.exp(np.mean(v))),s2=float(np.mean((s**2).mean(0)/s.mean(0)**2)),s_q50=float(np.median(s)),s_q99=float(np.quantile(s,.99)));print(d,l,{k:round(z,2) for k,z in R[f'{d}_{l}'].items()},flush=True)
json.dump(R,open(sys.argv[1],'w'),indent=1)
