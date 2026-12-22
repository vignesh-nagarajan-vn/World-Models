"""Pre-2022 snapshots: simulator z under candidate supply definitions against the panel's z for the same addresses."""
import os,sys,numpy as np,pandas as pd,torch
sys.path[:0]=['experiments','.']; torch.set_num_threads(3)
import run_real_m1_forecast as F
from run_real_m1_forecast import RC
from wmcredit.data import real_world as RW
from wmcredit.agents.features import Z_NAMES
prot=sys.argv[1]; X=os.environ['WM_EXTRACT']+'/'
data=RC.load_protocol_data(prot,X+'snapshots','experiments/results/d1_prices',X+'actions_v3','experiments/results/w2_real')
A=pd.read_csv(f'experiments/results/g1_positions/{prot}_daily_assets.csv.gz'); A=A[A.date<'2022-01-02']
g={d:x for d,x in A.groupby('date')}
with np.load(X+f'actions_v3/{prot}_actions.npz',allow_pickle=False) as a: days,day,Z,debt,user,users=a['days'],a['day'],a['z'].copy(),a['debt_eth'],a['user'],a['users']
wm=RC.build_world_model(data,'sparse+history'); sim=wm.simulator()
print(prot,'date | panel u, br (debt-weighted) | old u br | stable D/S u br | stable debt-weighted u br'); G=[]
for e in [e for e in data.snapshots if e['why'].startswith('monthly') and '2020-12-31'<e['date']<'2022-01-01' and e['date'] in data.day_index]:
    k=np.flatnonzero(day==int(np.searchsorted(days,e['date']))); w=debt[k]; b=RC.snapshot_state(data,e); st=b.state
    x=g[e['date']]; s=x.asset.map(RW.asset_class).eq('stable').to_numpy(); p=np.nan_to_num(x.price_eth.to_numpy(float)); D=(np.nan_to_num(x.borrowed_variable)+np.nan_to_num(x.borrowed_stable))*p; Q=np.nan_to_num(x.supplied.to_numpy(float))*p; u=D/np.maximum(Q,1e-9)
    ref=[D[s].sum()/Q[s].sum(),(D[s]*u[s]).sum()/D[s].sum()]; out=[]
    for r in [None]+ref:
        t=st.copy()
        if r is not None: t.lp_supply=t.debt[:,1].sum()/r
        out.append(sim.rates(t)[:2]); z=sim.features(t)
    pos={str(users[user[i]]):i for i in k}; ii=[(j,pos[q]) for j,q in enumerate(b.users) if q in pos]; j,i=map(np.array,zip(*ii)); big=debt[i]*float(data.extras["eth_usd"][data.t(e["date"])])>=1e6
    G.append(np.stack([np.median(z[j]-Z[i],0),np.average(z[j][big]-Z[i][big],axis=0)])); print(e['date'],round(np.average(Z[k,3],weights=w),2),round(np.average(Z[k,1],weights=w),3),'|',*[f'{a:.2f} {c:.3f} |' for a,c in out],len(j),'of',len(b.users))
print('after the debt-weighted fix, sim minus panel: median all; mean of >=$1M'); 
for q,n in enumerate(Z_NAMES): print(f'{n:16s}',np.round(np.mean(G,0)[:,q],3))
