"""Second batch, added after an internal review of the draft. The frozen scripts are imported unchanged. New names give new seeds.

    python addendum.py tuned DOMAIN LEVEL OUT [--split dev|test]     shock matching against absolute error with a tuned clipping norm, ten training sets
    python addendum.py cert DOMAIN OUT                               certificate.py on a new domain, or with everything trained at the critical level (DOMAIN@top)
    python addendum.py abs OUT                                       predator and prey with the absolute sensitivity |s| instead of s
Contagion with a shock that acts wherever the learned part acts: 'contagion_rate' shifts infectiousness at every step, so Theorem 1 applies to it.
Clipping at norm c equals scaling the loss by 1/c and clipping at 1, because Adam ignores the scale of gradients. So tuning c needs no new trainer.
"""
import sys,json,time,argparse
import domains as M,losses as Z,train as T
import jax.numpy as jnp,numpy as np
CLIPS=(.01,.03,.1,.3,1.);LRS=(2.5e-4,1e-3,4e-3,1.6e-2)
class ContagionRate(M.Contagion):
    name='Network contagion, rate shock';su=.06
    def step(s,B,x,v,w,t):
        h=(x['W']*jnp.maximum(B[...,0]+w,0))@v[0]+jnp.where(t<5,.2,0.)*x['b']*x['u'];return jnp.stack([1-(1-.75*v[0])*jnp.exp(-h),1-(1-v[1])*jnp.exp(-h)])
ContagionRate.__name__='Contagion'                        # surrogate.py looks up node features by class name
D=M.DOMAINS;D['contagion_rate']=ContagionRate()
for d in('spiral','firesale','switch'): D[d+'+']=D[d]
for d in('spiral','firesale','switch','contagion_rate'):
    c=type(D[d]);o=object.__new__(c);o.__dict__.update(D[d].__dict__);o.levels=(D[d].levels[-1],);D[d+'@top']=o
for c in CLIPS: Z.LOSS[f'mae@{c}']=(lambda c:lambda y,s,o,a:Z.mae(y,s,o,a)/c)(c)
def tuned(dom,level,split,seeds=10,n=1000,rel=1.):
    R=T.cell(dom,level,'shift',['shock']+[f'mae@{c}_clip' for c in CLIPS],seeds,n,1500,split,rel,LRS);c=min((m for m in R if m.startswith('mae@')),key=lambda m:min(R[m]['val'].values()));R['mae_tuned']=dict(R[c],chosen=c);return R
if __name__=='__main__':
    q=argparse.ArgumentParser();q.add_argument('job');q.add_argument('rest',nargs='+');q.add_argument('--split',default='dev');a=q.parse_args();t=time.time()
    if a.job=='tuned':
        d,l,out=a.rest;R=tuned(d,float(l),a.split);s,m=np.array(R['shock']['clean']),np.array(R['mae_tuned']['clean']);print(d,l,'shock',s.mean().round(4),'tuned',m.mean().round(4),R['mae_tuned']['chosen'],'ratio',(s.mean()/m.mean()).round(3))
    elif a.job=='cert': import certificate as C;d,out=a.rest;R=C.run(d,4,1000,1500,a.split,.33);print(d,{l:(np.mean(e['error_hybrid']).round(3),np.mean(e['error_learned']).round(3),*[np.mean([z['coverage'] for z in e[m]]).round(3) for m in('shock','scaled','output','learned')]) for l,e in R.items()})
    else:
        out,=a.rest;Z.LOSS['shock_l2']=lambda y,s,o,a:jnp.abs(y-o)/Z.sg(jnp.abs(s)+1e-9)/a['su'];D['predprey+']=D['predprey'];R=T.cell('predprey+',1.3,'shift',['shock_l2','shock_maj','mae_clip'],5,1000,1500,a.split,1.);R['shock_abs']=R.pop('shock_l2')
    R['seconds']=time.time()-t;json.dump(R,open(out,'w'),indent=1,default=float);print(round(R['seconds']),'s')
