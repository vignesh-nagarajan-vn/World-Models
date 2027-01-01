"""POST HOC, written after the first test scores were seen.   rescore.py STEPS.npz RUN_DIR STEPS_UNSEEN.npz UNSEEN_DIR CHAIN_DIR OUT.json

The archive holds no open interest from 2024-03-04 to 2024-06-08 (the files do not exist at the source), and none for a few single days before that.
perp_data.py drops those bars, so the first step after a hole holds the whole price change of the hole, up to three months of it, while the liquidations
of the hole are lost: the recorded outcome of that hour is wrong. In the test this is one hour per contract, 2024-06-09 01:00.
This script scores the frozen predictions again without the hours whose first step follows a gap of more than one hour. Same rule for every model,
no model is refitted, and the frozen score is reported next to it."""
import sys,json,numpy as np,summarize as s
def gaps(f):
    h=np.load(f)['A'][...,0];g=np.isfinite(h[:,1:])&np.isfinite(h[:,:-1])&(h[:,1:]-h[:,:-1]>1);c,t=np.where(g);return np.unique(c*10**7+h[c,t+1].astype(int))
def main(a,ru,b,un,ch,out):
    rng=np.random.default_rng(0);J=dict(rule='hours whose first step follows a gap of more than one hour are dropped')
    for nm,f,d in(('perp',a,ru),('unseen',b,un)):
        G=gaps(f);R=s.load(d)
        if not R: continue
        k0=next(iter(R.values()))[0];keep=~np.isin(k0[0],G);J[nm+'_dropped']={f'{sd}>{x}':int((~keep&(k0[3][:,i]<-x)).sum()) for i,sd in((0,'long'),(1,'short')) for x in(.02,.04,.07)};R={k:[tuple(q[keep] for q in v) for v in V] for k,V in R.items()};J[nm]={f'{sd}>{x}':s.score(R,i,x,rng) for i,sd in((0,'long'),(1,'short')) for x in(.02,.04,.07)}
        print(nm,'gap hours dropped',J[nm+'_dropped'])
        for k,v in J[nm].items():
            print(f"\n{nm} {k}: {v['hours']} contract-hours on {v['days']} days, top three days hold {100*v['top3_day_share']:.0f}%")
            for m,e in sorted(v['events'].items(),key=lambda q:-q[1]['d2']): print(f"   {m:30s} {e['d2']:7.3f} [{e['lo']:.3f}, {e['hi']:.3f}]  total {e['ratio']:.2f}  MAE {e['mae']:.3f}  behind ours {(e['behind_ours'] or 0):.3f} [{e['behind_lo']:.3f}, {e['behind_hi']:.3f}]  seeds {e['seeds']}")
    import glob
    C={}
    for f in sorted(glob.glob(ch+'/*.json')): j=json.load(open(f));C.setdefault(j['model']+'|'+j['mode'],[]).append(j['table'])
    J['chain']={k:{d:{q:float(np.mean([t[d][q] for t in v])) for q in v[0][d]} for d in v[0]} for k,v in C.items()};json.dump(J,open(out,'w'),indent=1)
if __name__=='__main__': main(*sys.argv[1:7])
