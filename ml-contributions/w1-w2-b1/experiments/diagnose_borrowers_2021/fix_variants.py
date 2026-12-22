import sys,os,time,numpy as np,torch
sys.path[:0]=['experiments','.']; torch.set_num_threads(4)
import run_real_m1_forecast as F
from run_real_m1_forecast import RC,E3,PositionSnapshot,Realised
import wmcredit.agents.flow_sizes as FS, run_w2_sizes_real as WS
prot,shard,out=sys.argv[1:4]; i,n=map(int,shard.split('/')); X=os.environ['WM_EXTRACT']+'/'
data=RC.load_protocol_data(prot,X+'snapshots','experiments/results/d1_prices',X+'actions_v3','experiments/results/w2_real')
mon=[e for e in data.snapshots if e['why'].startswith('monthly') and e['date'] in data.day_index]
pairs=[(x,y) for x,y in zip(mon[:-1],mon[1:]) if x['date']>='2021-01-01' and y['date']<='2022-01-01'][i::n]
wm=RC.build_world_model(data,'sparse+history'); P=wm.borrower; base=P.sizes; GRID=np.linspace(.05,2.,800); R=10
r=WS.load(X+f'actions_v3/{prot}_actions.npz'); held=np.array([WS._held_out(str(u)) for u in r['users']])[r['user']]
m=~WS.crisis_mask(r['days'])[r['day']]&~r['liquidated']&~held&(r['days'][r['day']]<'2022-01-01')
FINE=(1e2,1e3,1e4,1e5,1e6,1e7); OLD=FS.DEBT_EDGES
def edges(e): FS.DEBT_EDGES=e; FS.N_DEBT=len(e)+1
edges(FINE); fine=FS.FlowSizes.fit(r['action'][m],r['debt_usd'][m],r['z'][m,0],r['net_coll'][m],r['net_debt'][m],r['closed'][m]); edges(OLD); del r
with np.load(X+f'actions_v3/{prot}_actions.npz',allow_pickle=False) as a: days,zday,Z,debt=a['days'],a['day'],a['z'][:,3].copy(),a['debt_eth']
RET,DEL=.30,np.array([1,1,2,3,4,5,7,7,10,14,18,24])          # share of closers back in 30 days and delays, from the panel
for e0,e1 in pairs:
    t=time.time(); t0,t1=data.t(e0['date']),data.t(e1['date']); b0,b1=RC.snapshot_state(data,e0),RC.snapshot_state(data,e1)
    snap=PositionSnapshot.load(os.path.join(data.snap_dir,e1['file'])); mt=E3._true_eth_map(snap,b1.users); V=lambda q:F.Curve(q if len(q) else np.zeros((0,2))).V(GRID)
    k=zday==int(np.searchsorted(days,e0['date'])); us=float((Z[k]*debt[k]).sum()/debt[k].sum()); y=V(mt); M=mt[:,1].sum(); res={}
    for name in('base','U','S','R','USR'):
        P.sizes=fine if 'S' in name else base; edges(FINE if 'S' in name else OLD); old=wm.price; wm.price=Realised(data.extras['ret'][t0:t1]); sim=wm.simulator(); cur=[]
        for q in range(R):
            P.rng=np.random.default_rng([int(e0['date'].replace('-','')),q]); P.set_positions(list(b0.users),e0['date']); st=b0.state.copy(); g=np.random.default_rng(q); h=np.random.default_rng(q+99); back={}
            if 'U' in name: st.lp_supply=float(st.debt[:,1].sum())/us
            wm.price.reset()
            for d in range(t1-t0):
                if 'R' in name:
                    for j,c,dd in back.pop(d,[]): st.collateral[j],st.debt[j]=c,dd
                pc,pd=st.collateral.copy(),st.debt.copy(); sim.step(st,data.X[t0+d],g,False)
                if 'R' in name:
                    for j in np.flatnonzero((pd.sum(1)>0)&(st.debt.sum(1)<=0)&(st.collateral.sum(1)>=0)):
                        if h.random()<RET: back.setdefault(d+int(h.choice(DEL)),[]).append((j,pc[j],pd[j]))
            cur.append(V(F.clip(wm.liquidation_map(st))))
        wm.price=old; edges(OLD); res[name]=np.array(cur)
    np.savez_compressed(f"{out}/{prot}_{e0['date']}.npz",true=y,mass=M,u_star=us,u_sim=float(b0.state.debt[:,1].sum()/b0.state.lp_supply),**res); print(prot,e0['date'],round(time.time()-t),'s util',round(us,2),flush=True)
