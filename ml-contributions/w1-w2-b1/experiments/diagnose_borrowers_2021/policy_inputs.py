"""policy on the panel's own inputs against the simulator's inputs, same address and day (2021)"""
import os,sys,numpy as np,torch
sys.path[:0]=['experiments','.']; torch.set_num_threads(4)
import run_real_m1_forecast as F
from run_real_m1_forecast import RC
prot=sys.argv[1]; dates=sys.argv[2].split(','); X=os.environ['WM_EXTRACT']+'/'
data=RC.load_protocol_data(prot,X+'snapshots','experiments/results/d1_prices',X+'actions_v3','experiments/results/w2_real')
wm=RC.build_world_model(data,'sparse+history'); P=wm.borrower
z=np.load(X+f'actions_v3/{prot}_actions.npz',allow_pickle=False); days=z['days']; day=z['day']; uid={u:i for i,u in enumerate(z['users'])}
real=np.zeros((4,5)); pan=np.zeros((4,5)); simz=np.zeros((4,5)); n=np.zeros(4); dz=[]; w8=[]
for d in dates:
    e0=next(e for e in data.snapshots if e['date']==d and e['why'].startswith('monthly')); t0=data.t(d); di=int(np.searchsorted(days,d)); b0=RC.snapshot_state(data,e0); us=list(b0.users)
    s=np.flatnonzero(day==di); lut={int(u):k for u,k in zip(z['user'][s],s)}
    keep=[(i,lut[uid[u]]) for i,u in enumerate(us) if u in uid and uid[u] in lut]; i,k=map(np.array,zip(*keep))
    P.rng=np.random.default_rng(0); P.set_positions(us,d); Zs=wm.simulator().features(b0.state); Zp=z['z'][k]
    q=np.digitize((b0.state.debt*b0.state.price).sum(1)[i],[1e5,1e6,1e7]); x=data.X[t0]; dz.append(Zs[i]-Zp); w8.append(q)
    def freq(Z):
        T,Ds,Ag=P.types.copy(),P.dsa.copy(),P.age.copy(); out=np.zeros((len(i),5)); full=wm.simulator().features(b0.state).copy(); full[i]=Z
        for r in range(150):
            P.dsa,P.age=Ds.copy(),Ag.copy(); a,_=P.act(full,x,np.random.default_rng(r)); out[np.arange(len(i)),a[i]]+=1
        P.dsa,P.age=Ds,Ag; return out/150
    fp,fs=freq(Zp),freq(Zs[i])
    # realised actions over the next 5 days for the same addresses, to cut noise
    for b in range(4):
        m=q==b; n[b]+=m.sum(); pan[b]+=fp[m].sum(0); simz[b]+=fs[m].sum(0)
        sel=(day>=di)&(day<di+5)&np.isin(z['user'],z['user'][k[m]]); c=np.bincount(z['action'][sel],minlength=5); real[b]+=c/c.sum()*m.sum()
print(prot,'n',n.astype(int)); 
for b,nm in enumerate(['<100k','100k-1M','1-10M','>10M']):
    for t,v in(('real',real),('panel z',pan),('sim z',simz)): v=v[b]/n[b]; print(f'{nm:8s}{t:8s} act {1-v[0]:.3f} mix {np.round(v[1:]/(1-v[0]),2)}')
D=np.concatenate(dz); W=np.concatenate(w8); print('sim z minus panel z, median and 90% |.| per feature (debt>=100k)'); D=D[W>=1]; print(np.round(np.median(D,0),3)); print(np.round(np.quantile(abs(D),.9,axis=0),3))
