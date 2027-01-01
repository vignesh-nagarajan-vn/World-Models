"""Tables and intervals from saved predictions.   summarize.py RUN_DIR [UNSEEN_DIR] [CHAIN_DIR] OUT.json

Score: share of Poisson deviance explained over the hours where price fell by more than x (1 is perfect, 0 is the average of those hours, which no model knew).
Seeds are averaged as scores. Intervals and comparisons resample whole calendar days across all contracts, 4000 times, so one crash day counts once."""
import sys,glob,os,json,numpy as np
dev=lambda y,p:2*(y*np.log(np.maximum(y,1e-12)/np.maximum(p,1e-9))-(y-p))
def load(d):
    R={}
    for f in sorted(glob.glob(d+'/*.npz')):
        m,mode,seed=os.path.basename(f)[:-4].rsplit('_',2);z=np.load(f);R.setdefault((m,mode),[]).append((z['key'],np.minimum(z['pred'],1).astype(float),z['y'].astype(float),z['drop'].astype(float)))
    return R
def score(R,side,x,rng,B=4000,ref=('fragility','calm')):
    k0=next(iter(R.values()))[0];sel=k0[3][:,side]<-x;y=k0[2][sel,side];day=(k0[0][sel]%10**7)//24;u,i=np.unique(day,return_inverse=True);W=rng.multinomial(len(u),np.ones(len(u))/len(u),B);sm=lambda a:np.bincount(i,a,len(u));Y,n=sm(y),np.bincount(i,minlength=len(u));out=dict(hours=int(sel.sum()),days=len(u),events={})
    yl=sm(y*np.log(np.maximum(y,1e-12)));null=lambda W:2*(W@yl-(W@Y)*np.log(np.maximum(W@Y,1e-12)/np.maximum(W@n,1)));Dm={}
    for k,v in R.items(): assert all((a[0]==k0[0]).all() for a in v);Dm[k]=np.mean([sm(dev(y,np.maximum(a[1][sel,side],1e-9))) for a in v],0)
    one=np.ones((1,len(u)));N0,NB=null(one)[0],null(W);top=np.argsort(-Y)[:3];out['top3_day_share']=float(Y[top].sum()/Y.sum())
    for k,d in Dm.items():
        b=1-(W@d)/NB;diff=(W@d-W@Dm[ref])/NB if ref in Dm else b*0;s=[1-sm(dev(y,np.maximum(a[1][sel,side],1e-9))).sum()/N0 for a in R[k]]
        out['events']['|'.join(k)]=dict(d2=float(1-d.sum()/N0),lo=float(np.quantile(b,.025)),hi=float(np.quantile(b,.975)),seeds=[round(float(a),4) for a in s],ratio=float(np.mean([a[1][sel,side].sum() for a in R[k]])/y.sum()),mae=float(100*np.mean([np.abs(a[1][sel,side]-y).mean() for a in R[k]])),behind_ours=float(-(1-d.sum()/N0)+(1-Dm[ref].sum()/N0)) if ref in Dm else None,behind_lo=float(np.quantile(diff,.025)),behind_hi=float(np.quantile(diff,.975)))
    return out
if __name__=='__main__':
    a=sys.argv[1:];out=a.pop();rng=np.random.default_rng(0);J={}
    for nm,d in zip(('perp','unseen'),a[:2]):
        if not os.path.isdir(d): continue
        R=load(d);J[nm]={f'{s}>{x}':score(R,i,x,rng) for i,s in((0,'long'),(1,'short')) for x in(.02,.04,.07)}
        for k,v in J[nm].items():
            print(f"\n{nm} {k}: {v['hours']} contract-hours on {v['days']} days, top three days hold {100*v['top3_day_share']:.0f}% of liquidations")
            for m,e in sorted(v['events'].items(),key=lambda q:-q[1]['d2']): print(f"   {m:28s} {e['d2']:7.3f} [{e['lo']:.3f}, {e['hi']:.3f}]  total {e['ratio']:.2f}  MAE {e['mae']:.3f}  behind ours {e['behind_ours'] if e['behind_ours'] is None else round(e['behind_ours'],3)} [{e['behind_lo']:.3f}, {e['behind_hi']:.3f}]  seeds {e['seeds']}")
    if len(a)>2:
        C={}
        for f in sorted(glob.glob(a[2]+'/*.json')): j=json.load(open(f));C.setdefault(j['model']+'|'+j['mode'],[]).append(j['table'])
        J['chain']={k:{d:{q:float(np.mean([t[d][q] for t in v])) for q in v[0][d]} for d in v[0]} for k,v in C.items()}
        for k,v in J['chain'].items(): print(f'\nchain {k:22s}',{d:(round(t['true'],3),round(t['pred'],3),'mae %.3f within %.2f rank %.2f'%(t['mae'],t['within'],t['rank'])) for d,t in v.items() if d in('0.10','0.15','0.20','0.30')})
    json.dump(J,open(out,'w'),indent=1)
