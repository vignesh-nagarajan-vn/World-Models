"""Scores and intervals of the second test, as summarize.py does for the first.   hole_score.py SEEN_DIR UNSEEN_DIR OUT.json"""
import sys,json,numpy as np,summarize as s
a,b,out=sys.argv[1:4];J={}
for nm,d in(('perp',a),('unseen',b)):
    R=s.load(d);rng=np.random.default_rng(0);J[nm]={f'{sd}>{x}':s.score(R,i,x,rng) for i,sd in((0,'long'),(1,'short')) for x in(.02,.04,.07)}
    for k,v in J[nm].items():
        print(f"\n{nm} {k}: {v['hours']} hours on {v['days']} days, top three days hold {100*v['top3_day_share']:.0f}%")
        for m,e in sorted(v['events'].items(),key=lambda q:-q[1]['d2']): print(f"   {m:30s} {e['d2']:7.3f} [{e['lo']:.3f}, {e['hi']:.3f}]  total {e['ratio']:.2f}  behind ours {e['behind_ours']:.3f} [{e['behind_lo']:.3f}, {e['behind_hi']:.3f}]")
json.dump(J,open(out,'w'),indent=1)
