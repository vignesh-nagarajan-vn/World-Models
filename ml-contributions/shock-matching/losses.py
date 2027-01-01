"""Shock matching: score a rollout by the input shock that would explain its error, not by the error itself.

For a model outcome y(theta, c), where c is a constant shift of the exogenous shock, the loss is |y - y_obs| / stop_grad(dy/dc). One extra
forward derivative gives dy/dc. For systems in which more shock never lowers the state, the gradient of this loss is a weighted average of
one-step ratios, so neither the horizon nor the branching ratio can make it explode (math-derivations/shock-matching.md, Theorem 1).
"""
import jax,jax.numpy as jnp
sg=jax.lax.stop_gradient
def response(f,eps=1e-6):
    """Outcome and its sensitivity to a constant shock shift; f maps a scalar shift to an array."""
    return jax.jvp(f,(0.,),(1.,))
def _norm(t): return jnp.sqrt(sum(jnp.sum(x**2) for x in jax.tree.leaves(t))+1e-24)
def huber(r,d): a=jnp.abs(r); return jnp.where(a<d,.5*r*r/d,a-.5*d)
# Every loss takes (y, s, y_obs, aux). aux: scale of outcomes (sy), learnable log noise scale (ls), spread under independent shocks (p),
# majorant sensitivity (m), and the per-example gradient norm (g), each present only if the loss asks for it.
def mse(y,s,o,a): return .5*(y-o)**2/a['sy']**2
def mae(y,s,o,a): return jnp.abs(y-o)/a['sy']
def hub(y,s,o,a): return huber((y-o)/a['sy'],.1)
def logl(y,s,o,a): e=a['eps']; return jnp.abs(jnp.log(jnp.maximum(y,0)+e)-jnp.log(jnp.maximum(o,0)+e))
def shock(y,s,o,a): return jnp.abs(y-o)/sg(s+1e-9)/a['su']
def shock_l2(y,s,o,a): return .5*((y-o)/sg(s+1e-9)/a['su'])**2
def shock_maj(y,s,o,a): return jnp.abs(y-o)/sg(a['m']+1e-9)/a['su']
def laplace(y,s,o,a): z=jnp.exp(a['ls'])*(jnp.abs(s)+1e-9); return jnp.abs(y-o)/z+jnp.log(z)
def gauss_ind(y,s,o,a): z=jnp.exp(a['ls'])*(a['p']+1e-9); return .5*((y-o)/z)**2+jnp.log(z)
def pernorm(y,s,o,a): return jnp.abs(y-o)/sg(a['g'])
LOSS=dict(mse=mse,mse_clip=mse,mae=mae,mae_clip=mae,huber=hub,log=logl,shock=shock,shock_l2=shock_l2,shock_maj=shock_maj,laplace=laplace,gauss_ind=gauss_ind,pernorm=pernorm)
LOSS.update({k+'_clip':LOSS[k] for k in('huber','log','laplace','gauss_ind','pernorm')})
