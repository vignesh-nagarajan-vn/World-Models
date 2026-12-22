"""2021, debt >= $1M: mean daily net debt flow as % of debt (value-weighted, each row capped at $50M), replacing one step at a time."""
import os,sys,numpy as np,torch
sys.path[:0]=['experiments','.']; torch.set_num_threads(4)
import run_real_m1_forecast as F
from run_real_m1_forecast import RC
from wmcredit.agents.flow_sizes import limit_scale
prot=sys.argv[1]; X=os.environ['WM_EXTRACT']+'/'
data=RC.load_protocol_data(prot,X+'snapshots','experiments/results/d1_prices',X+'actions_v3','experiments/results/w2_real')
wm=RC.build_world_model(data,'sparse+history'); P=wm.borrower; fs=P.sizes
a=np.load(X+f'actions_v3/{prot}_actions.npz',allow_pickle=False); days=a['days']; day=a['day']; usd=a['debt_eth']*a['eth_usd'][day]
lo,hi=np.searchsorted(days,'2021-01-01'),np.searchsorted(days,'2022-01-01'); user=a['user']; n_u=len(a['users'])
k=np.flatnonzero((day>=lo)&(day<hi)&(usd>=1e6)&~a['liquidated']); key=np.sort(day.astype(np.int64)*n_u+user); q=day[k].astype(np.int64)*n_u+user[k]+n_u; at=np.minimum(np.searchsorted(key,q),len(key)-1); gone=key[at]!=q
z=a['z'][k]; act=a['action'][k]; nd=np.maximum(np.nan_to_num(a['net_debt'][k].astype(float)),-1); nc=np.maximum(np.nan_to_num(a['net_coll'][k].astype(float)),-1); d=usd[k]; w=np.minimum(d,5e7); g=np.random.default_rng(0)
dsa,age=a['days_since_action'][k].astype(int),a['age_days'][k].astype(int); u=user[k]; dd=day[k]; names=a['users']
def show(l,ac,f): 
    s=[100*(w*np.where(ac==x,f,0)).sum()/w.sum() for x in(1,2,3,4)]; print(f'{l:58s} total {sum(s):+.2f}%/day | topup {s[0]:+.2f} repay {s[1]:+.2f} borrow {s[2]:+.2f} withdraw {s[3]:+.2f}')
print('=====',prot,'rows',len(k)); show('real actions, real flows',act,nd)
nxt=np.full(len(k),np.nan)
closed=gone&(nd<0)&(act>0); show('+ anyone repaying and gone next day counted as full close',act,np.where(closed,-1,nd))
gd=gone&(act>0)&(nd<0); print('   of these',gd.sum(),'closers: share with real repayment >=98%:',round(float((nd[gd]<-.98).mean()),2),'; value-weighted mean flow',round(float((w[gd]*nd[gd]).sum()/w[gd].sum()),2),'; gone with no repayment',int((gone&~(nd<0)).sum()))
def draw(ac):
    f=np.zeros((len(k),2)); m=ac>0; f[m]=fs.draw(ac[m],d[m],z[m,0],g); return f
cv=1.; dv=z[:,4]/np.exp(z[:,0]); cap=z[:,5]+dv
def lim(f): return f*limit_scale(dv,cap,f[:,0],f[:,1])[:,None]
R=[draw(act) for _ in range(5)]; f=np.mean([r[:,1] for r in R],0); show('+ sizes drawn from the fitted table',act,f); show('+ cut at the borrowing limit',act,np.mean([lim(r)[:,1] for r in R],0))
mix=torch.softmax(P.policy.log_mix,0).detach().numpy(); T=np.zeros(n_u,int); tr=P.train_users or {}
for i in np.unique(u):
    j=tr.get(str(names[i])); pr=P.resp[j]/P.resp[j].sum() if j is not None and j<len(P.resp) else mix; T[i]=g.choice(P.K,p=pr)
P.dsa=dsa.copy(); unk=dsa<0; feat=np.concatenate([z,np.stack([np.where(unk,0,np.log1p(np.maximum(dsa,0))),unk,np.log1p(np.maximum(age,0))],1)],1).astype(np.float32)
xb=np.zeros(len(P.x_names),np.float32); xb=P.gate.apply(xb,'borrower')
def pol(Zf):
    o=[]; 
    for r in range(5): ac,_=P.policy.act(Zf,xb,np.random.default_rng(r),types=T[u]); o.append((ac,lim(draw(ac))[:,1]))
    return np.concatenate([x for x,_ in o]),np.concatenate([y for _,y in o])
W=w; w=np.tile(W,5); ac,ff=pol(feat); show('+ actions from the learned policy, real inputs',ac,ff)
f2=feat.copy(); f2[:,3]-=.45; f2[:,1]-=.05; ac,ff=pol(f2); show('+ simulator utilization and rate',ac,ff)
w=W; print('realized flow by quarter:',[round(100*(W[s]*nd[s]).sum()/W[s].sum(),2) for s in [(dd>=np.searchsorted(days,f'2021-{m:02d}-01'))&(dd<np.searchsorted(days,f'2021-{m+3:02d}-01' if m<10 else '2022-01-01')) for m in(1,4,7,10)]])
