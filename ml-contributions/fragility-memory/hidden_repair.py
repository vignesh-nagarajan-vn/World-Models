"""Repair of group C after the sealed test was scored. The first step of one contract (xyz:ARM) has no open interest. Every neural model, ours included, returned no number for that contract from
there on, so group C had no score. Rule, written before any score of group C was seen: the contract is left out for every model, trees included. Check: start that contract one
step later, apply the same fitted models to this contract again, and score all 124 contracts.

  python3 hidden_repair.py drop WORK            copies scores/{main,ablation}/C0 to C0d without the contract
  python3 hidden_repair.py fill WORK            writes WORK/ARM.npz, the contract alone from its second step on
  python3 hidden_repair.py join WORK            joins C0d and the new predictions for the contract (scores/{main,ablation}/ARM) to C0f"""
import sys,os,glob,numpy as np
what,W=sys.argv[1:3];z=np.load(f'{W}/C0.npz');s=z['s'];i=int(np.where(s=='xyz:ARM')[0][0])
if what=='fill':
    A=z['A'][i:i+1].copy();ok=np.isfinite(A[0,:,0]);b=np.where(ok&~np.isfinite(A[0,:,6]))[0];print('steps without open interest',b.tolist(),'of',int(ok.sum()),'| contracts of C0 with any',np.where((np.isfinite(z['A'][...,0])&~np.isfinite(z['A'][...,1:]).all(-1)).any(1))[0].tolist(),i);assert len(b)==1;assert b[0]==np.where(ok)[0][0];A[0,b]=np.nan;np.savez_compressed(f'{W}/ARM.npz',A=A[:,:np.where(ok)[0].max()+1],s=s[i:i+1])
for t in('main','ablation') if what!='fill' else ():
    o=f'{W}/scores/{t}/'+('C0d' if what=='drop' else 'C0f')
    if t=='ablation':                                                             # the full layer with seed 0, so that the ablations are compared with the same seed
        import shutil
        for g in('A0','A1','B0','B1','C0','C1')+(('ARM',) if what=='join' else ()): shutil.copy(f'{W}/scores/main/{g}/ours_all_0.npz',f'{W}/scores/ablation/{g}/ours_all_0.npz')
    os.makedirs(o,exist_ok=True)
    for f in glob.glob(f'{W}/scores/{t}/C0/*.npz'):
        r=dict(np.load(f));k=r['key']//10**7!=i;r={a:v[k] for a,v in r.items()};assert np.isfinite(r['pred']).all()
        if what=='join': q=dict(np.load(f.replace('/C0/','/ARM/')));assert np.isfinite(q['pred']).all();q['key']=q['key']+i*10**7;r={a:np.concatenate([r[a],q[a]]) for a in r}
        np.savez_compressed(f'{o}/{os.path.basename(f)}',**r)
    print(t,what,len(k),'contract-hours, without the contract',int(k.sum()))
