import sys,os,time,numpy as np,torch
sys.path[:0]=['experiments','.']; torch.set_num_threads(4)
import run_real_m1_forecast as F
from run_real_m1_forecast import RC,E3,PositionSnapshot,Realised
prot,shard,out=sys.argv[1:4]; i,n=map(int,shard.split('/')); X=os.environ['WM_EXTRACT']+'/'
data=RC.load_protocol_data(prot,X+'snapshots','experiments/results/d1_prices',X+'actions_v3','experiments/results/w2_real')
mon=[e for e in data.snapshots if e['why'].startswith('monthly') and e['date'] in data.day_index]
pairs=[(x,y) for x,y in zip(mon[:-1],mon[1:]) if x['date']>='2021-01-01' and y['date']<='2022-01-01'][i::n]
wm=RC.build_world_model(data,'sparse+history'); P=wm.borrower; off=P.offsets; GRID=np.linspace(.05,2.,800); R=10
RET,DEL=.30,np.array([1,1,2,3,4,5,7,7,10,14,18,24])
for e0,e1 in pairs:
    t=time.time(); t0,t1=data.t(e0['date']),data.t(e1['date']); b0,b1=RC.snapshot_state(data,e0),RC.snapshot_state(data,e1)
    snap=PositionSnapshot.load(os.path.join(data.snap_dir,e1['file'])); mt=E3._true_eth_map(snap,b1.users); V=lambda q:F.Curve(q if len(q) else np.zeros((0,2))).V(GRID)
    y=V(mt); res={}; at={u:k for k,u in enumerate(b1.users)}; idx=np.array([at.get(u,-1) for u in b0.users]); px=b0.state.price; d0=(b0.state.debt*px).sum(1); d1=np.where(idx>=0,(b1.state.debt*b1.state.price).sum(1)[idx],0.)
    for name in('nocal','v6','v6R'):
        P.offsets=None if name=='nocal' else off; old=wm.price; wm.price=Realised(data.extras['ret'][t0:t1]); sim=wm.simulator(); cur=[]; dd=[]
        for q in range(R):
            wm.price.reset(); P.rng=np.random.default_rng([int(e0['date'].replace('-','')),q]); P.set_positions(list(b0.users),e0['date']); st=b0.state.copy(); g=np.random.default_rng(q); h=np.random.default_rng(q+99); back={}
            for d in range(t1-t0):
                if name=='v6R':
                    for j,c,e in back.pop(d,[]): st.collateral[j],st.debt[j]=c,e
                pc,pd=st.collateral.copy(),st.debt.copy(); sim.step(st,data.X[t0+d],g,False)
                if name=='v6R':
                    for j in np.flatnonzero((pd.sum(1)>0)&(st.debt.sum(1)<=0)&(st.collateral.sum(1)>=0)):
                        if h.random()<RET: back.setdefault(d+int(h.choice(DEL)),[]).append((j,pc[j],pd[j]))
            cur.append(V(F.clip(wm.liquidation_map(st)))); dd.append((st.debt*st.price).sum(1))
        wm.price=old; res[name]=np.array(cur); big=d0>=1e6; dd=np.array(dd); res[name+'_debt']=np.array([dd[:,big].sum(1).mean(),d1[big].sum(),d0[big].sum(),dd[:,~big].sum(1).mean(),d1[~big].sum(),d0[~big].sum()])
    np.savez_compressed(f"{out}/{prot}_{e0['date']}.npz",true=y,mass=mt[:,1].sum(),**res); print(prot,e0['date'],round(time.time()-t),flush=True)
