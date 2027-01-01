"""Five partly known systems. The rules are exact; one behavioural function inside them is unknown and has to be learned from outcomes only.

A domain gives sample(key, n, level) -> contexts (leading axis n), init(ctx), step(B, ctx, x, w, t) -> next state, out(B, ctx, x) -> observed
quantities, the true behaviour, and the shapes a network needs to stand in for it. `w` is the shock entering step t. `level` moves the system from
calm to critical. All but PredatorPrey are monotone: more shock never lowers any state.
"""
import jax,jax.numpy as jnp
sig=jax.nn.sigmoid;sp=jax.nn.softplus;cat=jnp.concatenate
class FireSale:
    """Borrowers hold a mix of three assets. A price drop makes them sell, sales push prices down, one index is observed. Unknown: when they sell."""
    name='Fire sale';T=60;every=60;N=12;A=3;zdim=2;odim=2;su=.03;levels=(.3,.8,1.3);eps=1e-3
    def sample(s,k,n,level):
        k=jax.random.split(k,6);N,A=s.N,s.A
        return dict(z=jax.random.normal(k[0],(n,N,2)),q=jax.random.dirichlet(k[1],jnp.ones(N),(n,)),mix=jax.random.dirichlet(k[2],jnp.ones(A),(n,N)),
                    kap=3*jax.random.uniform(k[3],(n,A),minval=.05*level,maxval=level),beta=3*jax.random.dirichlet(k[4],3*jnp.ones(A),(n,)),u=jax.random.uniform(k[5],(n,),minval=.02,maxval=.3))
    def behave_true(s,z): return jnp.stack([.12+.25*sig(2*z[...,0]+jnp.sin(3*z[...,1])),14+10*sig(3*z[...,1])],-1)
    def behave_net(s,o): return jnp.stack([sp(o[...,0]-1),jnp.exp(o[...,1]+2)],-1)
    def inputs(s,x): return x['z']
    def init(s,x): return jnp.zeros(s.A)
    def step(s,B,x,p,w,t): loc,k=B[...,0],B[...,1];f=sig(k*(x['mix']@p-loc))-sig(-k*loc);return (x['u']+w)*x['beta']+x['kap']*(x['mix'].T@(x['q']*f))
    def out(s,B,x,p): return p.mean()[None]
class Spiral(FireSale):
    """The same borrowers holding one asset. Feedback is undiluted, so some contexts sit almost exactly at the tipping point."""
    name='One-asset spiral';A=1;levels=(.3,.55,.8)
    def sample(s,k,n,level):
        k=jax.random.split(k,4);N=s.N
        return dict(z=jax.random.normal(k[0],(n,N,2)),q=jax.random.dirichlet(k[1],jnp.ones(N),(n,)),mix=jnp.ones((n,N,1)),kap=jax.random.uniform(k[2],(n,1),minval=.02,maxval=level),beta=jnp.ones((n,1)),u=jax.random.uniform(k[3],(n,),minval=.02,maxval=.3))
class Contagion:
    """Infection on a random weighted network. Known: bookkeeping and contacts. Unknown: how infectious a contact is, given both ends. Four totals are seen."""
    name='Network contagion';T=40;every=10;N=10;zdim=4;odim=1;su=.01;levels=(.35,.8,1.6);eps=1e-3
    def sample(s,k,n,level):
        k=jax.random.split(k,5);N=s.N;W=jax.random.exponential(k[0],(n,N,N))*(jax.random.uniform(k[1],(n,N,N))<.5)*(1-jnp.eye(N))
        return dict(z=jax.random.normal(k[2],(n,N,2)),W=W*level/N,b=jax.random.dirichlet(k[3],jnp.ones(N),(n,))*N,u=jnp.exp(jax.random.uniform(k[4],(n,),minval=-6.,maxval=-3.)))
    def behave_true(s,zz): return .15+1.1*sig(2*zz[...,0]+1.5*zz[...,1]*zz[...,2]-1.)[...,None]
    def behave_net(s,o): return sp(o-.3)
    def inputs(s,x): z=x['z'];N=s.N;sh=z.shape[:-1]+(N,2);return cat([jnp.broadcast_to(z[...,:,None,:],sh),jnp.broadcast_to(z[...,None,:,:],sh)],-1)
    def init(s,x): return jnp.zeros((2,s.N))
    def step(s,B,x,v,w,t):
        h=(x['W']*B[...,0])@v[0]+jnp.where(t<5,.2,0.)*x['b']*jnp.maximum(x['u']+w,0)
        return jnp.stack([1-(1-.75*v[0])*jnp.exp(-h),1-(1-v[1])*jnp.exp(-h)])            # infected share (25% recover a step), ever infected
    def out(s,B,x,v): return v[1].mean()[None]
class Switch:
    """Cooperative populations with a tipping point (neural or gene circuits). Known: coupling and decay. Unknown: the activation curve per unit."""
    name='Cooperative switch';T=80;every=40;N=10;zdim=2;odim=2;su=.05;levels=(.5,.9,1.3);eps=1e-2
    def sample(s,k,n,level):
        k=jax.random.split(k,4);N=s.N;W=jax.random.exponential(k[0],(n,N,N));W=W/W.sum(-1,keepdims=True)
        return dict(z=jax.random.normal(k[1],(n,N,2)),W=W*level*2.2*jax.random.uniform(k[2],(n,1,1),minval=.3,maxval=1.),u=jax.random.uniform(k[3],(n,),minval=0.,maxval=.8))
    def behave_true(s,z): return jnp.stack([.7+.6*jnp.tanh(z[...,0]*z[...,1]),3+2*sig(2*z[...,0])],-1)
    def behave_net(s,o): return jnp.stack([sp(o[...,0]+.3),sp(o[...,1]+2)],-1)
    def inputs(s,x): return x['z']
    def init(s,x): return jnp.zeros(s.N)
    def step(s,B,x,v,w,t): return .8*v+.2*(x['W']@sig(B[...,1]*(v-B[...,0]))+x['u']+w)
    def out(s,B,x,v): return v.mean()[None]
class Reservoirs:
    """A chain of reservoirs. Known: water balance. Unknown: release rule per dam. Storage damps shocks, so there is nothing to amplify: a control."""
    name='Reservoir chain';T=60;every=20;N=6;zdim=2;odim=2;su=.1;levels=(1.,2.,3.);eps=1e-2
    def sample(s,k,n,level):
        k=jax.random.split(k,3);return dict(z=jax.random.normal(k[0],(n,s.N,2)),r=jax.random.exponential(k[1],(n,s.T))*(jax.random.uniform(k[2],(n,s.T))<.3)*level*.3)
    def behave_true(s,z): return jnp.stack([.05+.3*sig(1.5*z[...,0]),1.+1.5*sig(2*z[...,1]*z[...,0])],-1)
    def behave_net(s,o): return jnp.stack([.6*sig(o[...,0]-1),sp(o[...,1]+1)],-1)
    def inputs(s,x): return x['z']
    def init(s,x): return jnp.ones(s.N)*.3
    def rel(s,B,v): return B[...,0]*v+.35*sp(6*(v-B[...,1]))/6
    def step(s,B,x,v,w,t): o=s.rel(B,v);return v-o+cat([jnp.zeros(1),o[:-1]])+(x['r'][t]+w)*jnp.where(jnp.arange(s.N)==0,.68,.08)
    def out(s,B,x,v): return s.rel(B,v)[-1:]
class PredatorPrey:
    """Two species on patches. Known: births, deaths, diffusion. Unknown: the feeding rate per patch. NOT monotone: more prey now means fewer later."""
    name='Predator and prey (not monotone)';T=80;every=20;N=5;zdim=2;odim=1;su=.05;levels=(.8,1.3,1.8);eps=1e-2;monotone=False
    def sample(s,k,n,level):
        k=jax.random.split(k,3);return dict(z=jax.random.normal(k[0],(n,s.N,2)),x0=.4+.5*jax.random.uniform(k[1],(n,2,s.N)),g=level*jax.random.uniform(k[2],(n,1),minval=.7,maxval=1.3))
    def behave_true(s,z): return (.6+.9*sig(1.5*z[...,0]*z[...,1]))[...,None]
    def behave_net(s,o): return sp(o+.5)
    def inputs(s,x): return x['z']
    def init(s,x): return x['x0']
    def step(s,B,x,v,w,t):
        a,b=v;f=B[...,0]*a*b/(1+.4*a);d=lambda y:.05*(jnp.roll(y,1)+jnp.roll(y,-1)-2*y)
        return jnp.stack([jnp.maximum(a+.12*(x['g']*a*(1-a/2.5)-f+w)+d(a),1e-3),jnp.maximum(b+.12*(.8*f-.5*b)+d(b),1e-3)])
    def out(s,B,x,v): return v[0].mean()[None]
DOMAINS=dict(firesale=FireSale(),contagion=Contagion(),switch=Switch(),reservoirs=Reservoirs(),predprey=PredatorPrey(),spiral=Spiral())
def roll(D,B,x,c=0.,e=None,trunc=0):
    """Observed outcomes. c shifts every shock; e adds one shock per step; trunc>0 lets gradients flow through the last `trunc` steps only."""
    e=jnp.zeros(D.T) if e is None else e
    def one(v,t): v=jnp.where(t%D.every<D.every-trunc,jax.lax.stop_gradient(v),v) if trunc else v;return D.step(B,x,v,c+e[t],t),None
    def outer(v,ts): v=jax.lax.scan(one,v,ts)[0];return v,D.out(B,x,v)
    return jax.lax.scan(outer,D.init(x),jnp.arange(D.T).reshape(-1,D.every))[1].ravel()
def majorant(D,B,x):
    """Response of the system with absolute Jacobians to a unit shift: equals dy/dc when the system is monotone, and stays positive when it is not."""
    v0=D.init(x);f=lambda v,w,t:D.step(B,x,v.reshape(v0.shape),w,t).ravel()
    def one(c,t): v,m=c;J=jax.jacfwd(f,0)(v,0.,t);d=jax.jacfwd(f,1)(v,0.,t);return (f(v,0.,t),jnp.abs(J)@m+jnp.abs(d)),None
    def outer(c,ts): c=jax.lax.scan(one,c,ts)[0];return c,jnp.abs(jax.jacfwd(lambda v:D.out(B,x,v.reshape(v0.shape)))(c[0]))@c[1]
    return jax.lax.scan(outer,(v0.ravel(),jnp.zeros(v0.size)),jnp.arange(D.T).reshape(-1,D.every))[1].ravel()
