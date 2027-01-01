"""POST HOC. Intervals for the old tests with the running hour hidden.   stress_table.py TEST.npz HID_TEST TESTQ.npz HID_TESTQ HID_TEST2 HID_TEST2Q OUT.json   (output of stress.py; bad hours dropped as in rescore.py)"""
import sys,json,numpy as np,summarize as s
from rescore import gaps
a,A,b,B,C,D,out=sys.argv[1:8];rng=np.random.default_rng(0);J={}
for nm,d,f in(('test1',A,a),('new1',B,b),('test2',C,None),('new2',D,None)):
    R=s.load(d)
    if f: k=~np.isin(next(iter(R.values()))[0][0],gaps(f));R={m:[tuple(q[k] for q in v) for v in V] for m,V in R.items()}
    J[nm]={f'{w}>{x}':s.score(R,i,x,rng) for i,w in((0,'fall'),(1,'rise')) for x in(.04,.07)}
    for k in('fall>0.04','rise>0.04'): print(nm,k,' '.join('%s %.2f (%+.2f [%.2f, %.2f])'%(m,e['d2'],e['behind_ours'],e['behind_lo'],e['behind_hi']) for m,e in sorted(J[nm][k]['events'].items(),key=lambda q:-q[1]['d2'])[:7]))
json.dump(J,open(out,'w'),indent=1)
