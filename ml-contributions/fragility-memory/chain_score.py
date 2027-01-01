"""Scores of the on-chain benchmark in dollars.   chain_score.py CHAIN.npz RUN_DIR OUT.json
Each day every market's predicted share is multiplied by its debt and summed: how much debt would be liquidated if prices fell by d tomorrow?
err: mean absolute error over the mean true amount.  corr: rank correlation over days.  Intervals: circular blocks of 30 days, 2000 draws."""
import sys,glob,os,json,numpy as np
from scipy.stats import spearmanr
import core
def main(f,runs,out):
    import chain;D=chain.Data(f);R={};J={}
    for g in sorted(glob.glob(runs+'/*.npz')): z=np.load(g);m,mode,s=os.path.basename(g)[:-4].rsplit('_',2);te=z['te'];R.setdefault(f'{m}|{mode}',[]).append(np.minimum(z['F'],1))
    B=np.where(te,np.nan_to_num(D.B),0);days=np.where(te.any(0))[0];n=len(days);rng=np.random.default_rng(0);idx=(rng.integers(0,n,(2000,-(-n//30)))[:,:,None]+np.arange(30)).reshape(2000,-1)[:,:n]%n
    for i,d in enumerate(D.DEL):
        if d not in(.05,.1,.15,.2,.3,.4): continue
        T=(np.where(te,D.T[...,i],0)*B).sum(0)[days];J[f'{d:.2f}']=o=dict(true_usd=float(T.mean()),share=float((T/B.sum(0)[days]).mean()),models={});E={}
        for k,v in R.items():
            Q=[(np.where(te,F[...,i],0)*B).sum(0)[days] for F in v];e=np.mean([np.abs(q-T) for q in Q],0);E[k]=e;w=B[te]/B[te].mean();o['models'][k]=dict(err=float(e.mean()/T.mean()),total=float(np.mean(Q)/T.mean()),corr=float(np.mean([spearmanr(q,T)[0] for q in Q])),seeds=[round(float(np.abs(q-T).mean()/T.mean()),4) for q in Q])
        ref=E['fragility|all']
        for k in E: b=(E[k][idx].mean(1)-ref[idx].mean(1))/T[idx].mean(1);o['models'][k].update(minus_ours=float((E[k].mean()-ref.mean())/T.mean()),lo=float(np.quantile(b,.025)),hi=float(np.quantile(b,.975)))
        print(f"drop {d:.0%}: true {T.mean()/1e6:.0f}m a day ({100*o['share']:.1f}% of debt)");[print(f"   {k:26s} error {a['err']:.2f}  total {a['total']:.2f}  rank corr {a['corr']:.2f}  minus ours {a['minus_ours']:+.2f} [{a['lo']:+.2f}, {a['hi']:+.2f}]") for k,a in sorted(o['models'].items(),key=lambda q:q[1]['err'])]
    json.dump(J,open(out,'w'),indent=1)
if __name__=='__main__': a=sys.argv[1:];sys.argv=['x'];main(*a)
