import os,sys,numpy as np,torch
sys.path[:0]=['experiments','.']; torch.set_num_threads(4)
from run_real_m1_forecast import RC
from wmcredit.agents.flow_sizes import limit_flows
from wmcredit.agents.calibration import size_group
prot=sys.argv[1]; X=os.environ['WM_EXTRACT']+'/'
data=RC.load_protocol_data(prot,X+'snapshots','experiments/results/d1_prices',X+'actions_v3','experiments/results/w2_real')
wm=RC.build_world_model(data,'sparse+history'); P=wm.borrower; fs=P.sizes
a=np.load(X+f'actions_v3/{prot}_actions.npz',allow_pickle=False); days=a['days']; day=a['day']; usd=a['debt_eth']*a['eth_usd'][day]
lo,hi=np.searchsorted(days,'2021-01-01'),np.searchsorted(days,'2022-01-01'); user=a['user']; n_u=len(a['users'])
k=np.flatnonzero((day>=lo)&(day<hi)&(usd>=1e6)&~a['liquidated'])
z=a['z'][k].astype(float); act=a['action'][k].astype(int); nd=np.maximum(np.nan_to_num(a['net_debt'][k].astype(float)),-1); d=usd[k]; w=d; g=np.random.default_rng(0)
dsa,age=a['days_since_action'][k].astype(int),a['age_days'][k].astype(int); u=user[k]; dd=day[k]
def show(l,ac,f,w=w):
    s=[100*(w*np.where(ac==x,f,0)).sum()/w.sum() for x in(1,2,3,4)]; big=100*(w*((f<=-.9)&(ac>0))).sum()/w.sum(); print(f'{l:52s} total {sum(s):+.2f}%/day | topup {s[0]:+.2f} repay {s[1]:+.2f} borrow {s[2]:+.2f} withdraw {s[3]:+.2f} | $-share closing {big:.2f} acting {100*(w*(ac>0)).sum()/w.sum():.1f}')
print('=====',prot,len(k)); show('real',act,nd)
dv=z[:,4]/np.exp(z[:,0]); cap=z[:,5]+dv
def draw(ac):
    f=np.zeros((len(ac),2)); m=ac>0; f[m]=fs.draw(ac[m],d[m],z[m,0],g); return f
R=[draw(act) for _ in range(5)]; show('drawn sizes',act,np.mean([r[:,1] for r in R],0)); show('+ limit',act,np.mean([limit_flows(dv,cap,r[:,0],r[:,1])[:,1] for r in R],0))
mix=torch.softmax(P.policy.log_mix,0).detach().numpy(); T=np.tile(mix,(n_u,1)); nm=a['users']
for i in np.unique(u):
    j=P.train_users.get(str(nm[i])); 
    if j is not None: T[i]=P.resp[j]/P.resp[j].sum()
TY=np.array([g.choice(P.K,p=T[i]) if True else 0 for i in range(n_u)])[u]
unk=dsa<0; feat=np.concatenate([z,np.stack([np.where(unk,0,np.log1p(np.maximum(dsa,0))),unk,np.log1p(np.maximum(age,0))],1)],1).astype(np.float32)
xd=np.clip((data.X[:,P.cols]-P.x_mean)/P.x_std,-8,8).astype(np.float32); xd=np.stack([P.gate.apply(v,'borrower') for v in xd]); di=np.array([data.day_index.get(str(days[q]),0) for q in dd])
print('gate open',[n for n in P.x_names if P.gate.apply(np.ones(len(P.x_names),np.float32),'borrower')[P.x_names.index(n)]!=0])
def pol(ft,xx,off):
    A,F=[],[]
    with torch.no_grad(): lg=P.policy.logits(torch.tensor(ft),torch.tensor(xx))[np.arange(len(k)),TY].numpy()+off
    p=np.exp(lg-lg.max(1,keepdims=True)); p/=p.sum(1,keepdims=True)
    for r in range(5): ac=(g.random(len(k))[:,None]>p.cumsum(1)).sum(1).clip(0,4); f=draw(ac); A.append(ac); F.append(limit_flows(dv,cap,f[:,0],f[:,1])[:,1])
    return np.concatenate(A),np.concatenate(F),p
W=np.tile(w,5); off=P.offsets[size_group(z)]
for l,ft,xx,o in(('policy, x at mean, no calibration',feat,0*xd[di],0*off),('policy, real x, no calibration',feat,xd[di],0*off),('policy, real x, calibrated',feat,xd[di],off)): ac,f,p=pol(ft,xx,o); show(l,ac,f,W)
print('by debt size, $-weighted: real repay+withdraw rate, policy rate; real mean flow | policy');
for a0,a1 in((1e6,1e7),(1e7,3e7),(3e7,1e8),(1e8,1e12)):
    m=(d>=a0)&(d<a1); 
    if m.sum(): M=np.tile(m,5); print(f'  ${a0:.0e} rows {m.sum():6d} addr {len(np.unique(u[m])):4d} share of $ {w[m].sum()/w.sum():.2f} rates real',np.round(100*np.bincount(act[m],minlength=5)[1:]/m.sum(),1),'policy',np.round(100*p[m].mean(0)[1:],1),f'flow real {100*(w[m]*nd[m]).sum()/w[m].sum():+.2f} policy {100*(W[M]*f[M]).sum()/W[M].sum():+.2f}')
