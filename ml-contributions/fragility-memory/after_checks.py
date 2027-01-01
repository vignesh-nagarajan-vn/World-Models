"""POST HOC checks, written after both tests were scored. No model of ours is refitted.   after_checks.py STEPS_TEST STEPS_TEST_NEW STEPS_HOLE RUNS RUNS_NEW HOLE HOLE_NEW EXTRA OUT.json
interval  P1 of the protocol again with 20,000 resamples and eight random seeds: does the interval of the gap exclude zero?
share     of the crowd that is crossed in an hour with a large fall, how much is liquidated?
offsets   our layer with its per-market offsets set to zero, on contracts it was trained on. The sequence rivals have no offsets.
start     the wrong hour after the hole stays in every model's memory for a while. Scores of the first test from later start dates on.
listing   without the first 24 hours of contracts listed during the test, where the sequence rivals can predict a near-total loss.
seeds     First Passage Attention and the transformer had one seed in the protocol. EXTRA/{perp,unseen,hole_perp,hole_unseen} holds two more."""
import sys,os,glob,json,pickle,numpy as np;from collections import OrderedDict
a=sys.argv[1:];sys.argv=['x'];import jax,jax.numpy as jnp,core,summarize as s,rescore as r;from perp import Data,SPLITS,H;from core import Cfg
ft,fq,fh,run,run_n,hole,hole_n,ex,out=a;cfg=Cfg(nx=0,ne=0);J={}
def drop(R,f): G=r.gaps(f);k=next(iter(R.values()))[0];keep=~np.isin(k[0],G);return {m:[tuple(q[keep] for q in v) for v in V] for m,V in R.items()}
R=drop(s.load(run_n),fq);R={k:v for k,v in R.items() if k in(('fragility','calm'),('ssm','all'))};J['interval']=[[round(e[q],4) for q in('behind_ours','behind_lo','behind_hi')] for i in range(8) for e in [s.score(R,0,.04,np.random.default_rng(i),B=20000)['events']['ssm|all']]];print(J['interval'],flush=True)
par=lambda i:jax.tree.map(jnp.array,pickle.load(open(f'{run}/fragility_calm_{i}.pkl','rb')))
def crossed(D,p):
    c=core.cell(p,cfg);g=lambda S,z:(lambda h,q:(q[0],(h,q[1])))((S[0]*core.crossed(cfg,jnp.floor(z[1]),z[3],z[4])).sum(-1),c(S,z));return [np.asarray(x)[:,:,0].T for x in jax.lax.scan(g,core.start(p,cfg,D.C),D.Z)[1]]
D=Data(ft,cfg.W);_,T1,T2=SPLITS['test'];h,o=crossed(D,par(0));HD=D.HD[D.inv][...,0];J['share']={f'>{x}':float(o[k].sum()/h[k].sum()) for x in(.04,.07) for k in [D.ok&(D.hr>=T1)&(HD<-x)]};print(J['share'],flush=True);J['offsets']={}
for nm,f,d,w in(('first',ft,run,(T1,T2)),('second',fh,hole,(H('2024-03-10'),H('2024-06-09')))):
    D=D if nm=='first' else Data(f,cfg.W);te=D.val&(D.hh>=w[0])&(D.hh<w[1]);R=s.load(d);V=[]
    for i in range(3): p=par(i);p['c'],p['e']=jnp.zeros((D.C,2)),jnp.zeros((D.C,p['e'].shape[1]));V.append((D.uk[te],np.minimum(D.hourly(np.swapaxes(np.asarray(jax.jit(lambda p,Z:core.run(p,cfg,core.start(p,cfg,D.C),Z))(p,D.Z)[1]),0,1))[te],1).astype(float),D.HY[te].astype(float),D.HD[te].astype(float)))
    R={k:v for k,v in R.items() if not k[0].startswith('fragility-')};R[('fragility-nooffset','calm')]=V;R=drop(R,f) if nm=='first' else R;J['offsets'][nm]={f'{sd}>{x}':{m:{q:e[q] for q in('d2','ratio')} for m,e in s.score(R,i,x,np.random.default_rng(0))['events'].items() if m.startswith('fragility')} for i,sd,x in((0,'long',.04),(0,'long',.07),(1,'short',.04))};print(nm,J['offsets'][nm],flush=True)
R=drop(s.load(run),ft);R={k:v for k,v in R.items() if not k[0].startswith('fragility-')};k=next(iter(R.values()))[0][0];at=lambda d:int(np.datetime64(d).astype('datetime64[h]').astype(int));h0=np.nanmin(np.load(ft)['A'][...,0],1);fresh=(k%10**7<h0[k//10**7]+24)
def best(kp,i,x):
    e=s.score({m:[tuple(q[kp] for q in v) for v in V] for m,V in R.items()},i,x,np.random.default_rng(0))['events'];m=max((m for m in e if not m.startswith('fragility')),key=lambda m:e[m]['d2']);return dict(ours=e['fragility|calm']['d2'],rival=m,d2=e[m]['d2'],gap=[e[m][q] for q in('behind_ours','behind_lo','behind_hi')])
J['start']={d:{f'>{x}':best(k%10**7>=at(d),0,x) for x in(.04,.07)} for d in('2024-06-10','2024-06-16','2024-07-01')};J['listing']={f'rise>{x}':best(~fresh,1,x) for x in(.02,.04)};print(J['start'],J['listing'],flush=True)
J['seeds']={}
for nm,f,d,e in(('first seen',ft,run,'perp'),('first new',fq,run_n,'unseen'),('second seen',None,hole,'hole_perp'),('second new',None,hole_n,'hole_unseen')):
    if not glob.glob(f'{ex}/{e}/*.npz'): continue
    R,E=s.load(d),s.load(f'{ex}/{e}')
    for k in E: R[k]=R[k]+E[k]
    R=drop(R,f) if f else R;J['seeds'][nm]={f'{sd}>{x}':{m:{q:v[q] for q in('d2','seeds','behind_ours','behind_lo','behind_hi')} for m,v in s.score(R,i,x,np.random.default_rng(0))['events'].items() if m.split('|')[0] in('fpa','transformer','ssm','gru','fragility')} for i,sd,x in((0,'long',.04),(0,'long',.07),(1,'short',.04))}
    for m in('fpa|all','fpa|calm','transformer|all','transformer|calm'): print(nm,m,{k:(round(v[m]['d2'],3),v[m]['seeds']) for k,v in J['seeds'][nm].items()},flush=True)
json.dump(J,open(out,'w'),indent=1)
