"""How tight is Theorem 5 on the systems of the grid? (post hoc, 2027-01-01)   python bound_check.py OUT
The model is the true system and the observed outcomes carry the noise of the grid, so the error is pure noise. For each context the range R of outcomes over
the shock interval and the density bound come from the sampler."""
import sys,json,numpy as np,jax,jax.numpy as jnp
import addendum,train as T,domains as M
def check(d,l,n=1500):
    D=M.DOMAINS[d];x,y,y0=T.outcomes(D,jax.random.PRNGKey(77),n,l,'shift',1.);B=D.behave_true(D.inputs(x));us=np.array(x['u']).reshape(n,-1)[:,0];lo,hi=us.min(),us.max()
    Y,s=jax.vmap(lambda B,x:jax.jvp(lambda c:M.roll(D,B,x,c),(0.,),(1.,)))(B,x);f=lambda u:np.array(jax.vmap(lambda B,x:M.roll(D,B,dict(x,u=jnp.broadcast_to(u,x['u'].shape))))(B,x));R=f(hi)-f(lo)
    e=np.abs(np.array(Y-y));L=(e/(np.array(s)+1e-9)).mean();return dict(bound=float(np.sqrt((R**2).mean()/(hi-lo)*L)),error=float(e.mean()),sd=float(np.array(y0).std()))
if __name__=='__main__':
    R={f'{d}_{l}':check(d,l) for d in('spiral','switch') for l in M.DOMAINS[d].levels};json.dump(R,open(sys.argv[1],'w'),indent=1)
    for k,v in R.items(): print(k,{a:round(b,3) for a,b in v.items()},'bound over error',round(v['bound']/v['error'],1))
