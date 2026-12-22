import os,sys,numpy as np,torch
sys.path[:0]=['experiments','.']; torch.set_num_threads(4)
import run_real_m1_forecast as F
from run_real_m1_forecast import RC,Realised
prot=sys.argv[1]; dates=sys.argv[2].split(','); X=os.environ['WM_EXTRACT']+'/'
data=RC.load_protocol_data(prot,X+'snapshots','experiments/results/d1_prices',X+'actions_v3','experiments/results/w2_real')
wm=RC.build_world_model(data,'sparse+history'); P=wm.borrower; fs=P.sizes
z=np.load(X+f'actions_v3/{prot}_actions.npz',allow_pickle=False); days=z['days']; day=z['day']; U=z['users']; uid={u:i for i,u in enumerate(U)}
k=day<np.searchsorted(days,'2022-01-01'); pu,pd_,pa,pn=z['user'][k],day[k],z['action'][k],z['net_debt'][k]
A={n:[] for n in('real_act','sim_act','real_close','sim_close','real_mix','sim_mix')}
Bk=['<100k','100k-1M','1-10M','>10M']; tot={(s,b):np.zeros(8) for s in('real','sim') for b in range(4)}
for d in dates:
    e0=next(e for e in data.snapshots if e['date']==d and e['why'].startswith('monthly')); t0=data.t(d); H=28; b0=RC.snapshot_state(data,e0); us=list(b0.users)
    q0=np.digitize((b0.state.debt*b0.state.price).sum(1),[1e5,1e6,1e7]); di=int(np.searchsorted(days,d)); ids=np.array([uid.get(u,-1) for u in us])
    lut=np.full(len(U),-1); lut[ids[ids>=0]]=np.flatnonzero(ids>=0); s=(pd_>=di)&(pd_<di+H)&(lut[pu]>=0)
    j,dd,a,nd=lut[pu[s]],pd_[s]-di,pa[s],pn[s]
    for b in range(4):
        m=q0[j]==b; c=(a>0)&(nd<-.98); tot['real',b]+=[m.sum(),(a[m]>0).sum(),c[m].sum(),*[(a[m]==x).sum() for x in(1,2,3,4)],0]
    for r in range(3):
        P.rng=np.random.default_rng([int(d.replace('-','')),r]); P.set_positions(us,d); st=b0.state.copy(); old=wm.price; wm.price=Realised(data.extras['ret'][t0:t0+H]); sim=wm.simulator(); g=np.random.default_rng(r)
        for t in range(H):
            pre=st.debt.copy(); alive=(pre*st.price).sum(1)>1e-3*(b0.state.debt*b0.state.price).sum(1); lg=sim.step(st,data.X[t0+t],g,True); clo=alive&((st.debt).sum(1)<.02*pre.sum(1))&(lg.action>0)
            for b in range(4):
                m=alive&(q0==b); aa=lg.action[m]; tot['sim',b]+=[m.sum(),(aa>0).sum(),clo[m].sum(),*[(aa==x).sum() for x in(1,2,3,4)],0]
        wm.price=old
print(prot,'per position-day: act | close | close given act | mix topup/repay/borrow/withdraw')
for b in range(4):
    for s in('real','sim'):
        v=tot[s,b]; print(f'{Bk[b]:8s}{s:5s} {v[1]/v[0]:.3f} | {v[2]/v[0]:.4f} | {v[2]/v[1]:.3f} |',np.round(v[3:7]/v[1],2))
print('fitted: rows',fs.meta, 'P(close) by action x size',np.round([[ (fs.pairs[s:s+c,1]<=-.98).mean() for s,c in zip(fs.start[4*a:4*a+4],fs.count[4*a:4*a+4])] for a in range(4)],2).tolist(),'counts',fs.count.tolist())
