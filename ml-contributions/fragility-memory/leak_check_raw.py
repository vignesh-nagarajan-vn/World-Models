"""Nothing of a hidden hour may reach a prediction of it, except its price. Checked on the raw steps, through the whole pipeline, for every model.

  python3 leak_check_raw.py STEPS.npz RUN_DIR FROM TO [hz=HOURS]
Per contract one busy hour (with hz: one block) is chosen in FROM..TO. Test 1 changes its volume, open interest and liquidations: no prediction up to and including that hour may move, later
ones must. Test 2 changes its prices: no earlier prediction may move, that hour's must. Test 3: test 1 on the first contract only, and no other contract may move.
Boosted trees and log-linear regression are checked through their features. The first version of this check changed prepared inputs, or an hour with one step, and missed a leak through a running mean of volume."""
import sys,os,glob,pickle,numpy as np
from hidden import Data,H,predict
from hidden_attn import whole
from hidden_trees import features
f,run,a,b=sys.argv[1:5];hz=int(dict(x.split('=') for x in sys.argv[5:]).get('hz',1));z=np.load(f);A=z['A'];h=A[...,0];lo,hi=H(a),H(b);tmp=f'/tmp/leak_{os.getpid()}.npz';HB=[]
for i in range(len(A)):
    k=np.isfinite(h[i])&(h[i]>=lo+48)&(h[i]<hi-48);u,c=np.unique(h[i][k]//hz,return_counts=True);HB.append(int(u[np.argmax(c)]) if len(u) else -1)
HB=np.array(HB);K=(h//hz)==HB[:,None];print('steps in the changed block, per contract',K.sum(1).tolist())
def made(kind):
    B=A.copy()
    if kind=='price': B[...,2:5][K]+=.03
    else:
        k=K.copy()
        if kind=='one': k[1:]=False
        B[...,5][k]*=5;B[...,7][k]+=.02*B[...,6][k];B[...,8][k]+=.02*B[...,6][k];B[...,6][k]*=.6
    np.savez(tmp,A=B,s=z['s']);return Data(tmp,hz),(features(tmp,Data(tmp,1).uk) if hz==1 else None)
D0=Data(f,hz);F0=features(f,Data(f,1).uk) if hz==1 else None;V={k:made(k) for k in('state','price','one')};os.remove(tmp);run_=lambda D,g:(lambda n,p:D.hourly(whole(n,p,D) if n in('transformer','fpa') else predict(D,n,p)))(os.path.basename(g).split('_')[0],pickle.load(open(g,'rb')));bad=0
def judge(name,k0,d):
    global bad
    c,t=k0//10**7,k0%10**7;B=HB[c];q=k0>=0;m=lambda w:float(d[w&q].max()) if (w&q).any() else 0.;kind=name[0];free='nomem' in name[1]
    if kind=='state': r=(m(t<=B),m(t>B));ok=r[0]==0 and (r[1]>0 or free);txt='up to and in the hour %.0e, later %.0e'
    elif kind=='price': r=(m(t<B),m(t==B));ok=r[0]==0 and r[1]>0;txt='earlier %.0e, in the hour %.0e'
    else: r=(m(c>0),m(c==0));ok=r[0]==0;txt='other contracts %.0e, the changed one %.0e'
    bad+=not ok;print('PASS' if ok else 'FAIL',name[1],kind,txt%r,flush=True)
for g in sorted(glob.glob(f'{run}/*.pkl')):
    R=run_(D0,g)
    for k,(D,_) in V.items(): assert (D.uk==D0.uk).all();judge((k,os.path.basename(g)[:-4]),D0.uk,np.abs(run_(D,g)-R).max(1))
if hz==1:
    for k,(_,F) in V.items(): judge((k,'tree features'),F0.index.values,(np.abs(F.fillna(-99)-F0.fillna(-99))).max(1).values)
print('ALL PASS' if not bad else f'{bad} FAILED');sys.exit(bad>0)
