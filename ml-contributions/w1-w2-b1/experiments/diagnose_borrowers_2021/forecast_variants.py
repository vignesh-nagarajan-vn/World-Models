"""2021 windows only: save forecast curves and end positions for borrower variants."""
import sys,os,time,json,numpy as np,torch
sys.path[:0]=['experiments','.']
import run_real_m1_forecast as F
from run_real_m1_forecast import RC,E3,XD,PositionSnapshot,Realised,Frozen
prot,shard,out=sys.argv[1],sys.argv[2],sys.argv[3]; i,n=map(int,shard.split('/')); torch.set_num_threads(4)
X=os.environ['WM_EXTRACT']+'/'
data=RC.load_protocol_data(prot,X+'snapshots','experiments/results/d1_prices',X+'actions_v3','experiments/results/w2_real')
mon=[e for e in data.snapshots if e['why'].startswith('monthly') and e['date'] in data.day_index]
pairs=[(x,y) for x,y in zip(mon[:-1],mon[1:]) if x['date']>='2021-01-01' and y['date']<='2022-01-01'][i::n]
wm=RC.build_world_model(data,'sparse+history'); policy=wm.borrower; GRID=np.linspace(.05,2.,800); R=10
class Mask:
    """the learned borrower, silenced where keep is False"""
    def __init__(s,b,keep): s.b,s.keep=b,keep; s.sizes=b.sizes
    def __getattr__(s,k): return getattr(s.__dict__['b'],k)
    def act(s,z,x,rng):
        a,f=s.b.act(z,x,rng); s.b.dsa=np.where(s.keep,s.b.dsa,s.b.dsa); a=np.where(s.keep,a,0); return a,f
for e0,e1 in pairs:
    t=time.time(); t0,t1=data.t(e0['date']),data.t(e1['date']); b0,b1=RC.snapshot_state(data,e0),RC.snapshot_state(data,e1)
    if not b0.kept or not b1.kept: print('skip',e0['date']); continue
    snap=PositionSnapshot.load(os.path.join(data.snap_dir,e1['file'])); mt=E3._true_eth_map(snap,b1.users); V=lambda m:F.Curve(m if len(m) else np.zeros((0,2))).V(GRID)
    usd=(b0.state.debt*b0.state.price).sum(1); big=usd>=1e6; res={}
    for name in ('frozen','learned','small_only','big_only'):
        wm.borrower=Frozen() if name=='frozen' else policy if name=='learned' else Mask(policy,~big if name=='small_only' else big)
        old=wm.price; wm.price=Realised(data.extras['ret'][t0:t1]); sim=wm.simulator(); cur,C,D,na=[],[],[],[]
        for r in range(1 if name=='frozen' else R):
            if name!='frozen': policy.rng=np.random.default_rng([int(e0['date'].replace('-','')),r]); policy.set_positions(list(b0.users),e0['date'])
            st=b0.state.copy(); sim.run(st,data.X[t0:t1],np.random.default_rng(r),record=False)
            cur.append(V(F.clip(wm.liquidation_map(st)))); C.append(st.collateral.copy()); D.append(st.debt.copy())
        wm.price=old; res[name+'_V']=np.array(cur)
        if name in('frozen','learned'): res[name+'_C'],res[name+'_D']=np.array(C),np.array(D)
    pos={u:k for k,u in enumerate(b1.users)}; idx=np.array([pos.get(u,-1) for u in b0.users])
    np.savez_compressed(f"{out}/{prot}_{e0['date']}.npz",true_V=V(mt),mass=mt[:,1].sum(),cohort_V=V(E3._true_eth_map(snap,[u for u in b1.users if u in set(b0.users)])),
        C0=b0.state.collateral,D0=b0.state.debt,C1=b1.state.collateral,D1=b1.state.debt,p0=b0.state.price,p1=b1.state.price,idx=idx,users=np.array(b0.users),**res)
    print(prot,e0['date'],len(b0.users),round(time.time()-t),'s',{k:round(float(np.abs(res[k+'_V']-V(mt)).max(1).mean()/mt[:,1].sum()),2) for k in('frozen','learned','small_only','big_only')},flush=True)
