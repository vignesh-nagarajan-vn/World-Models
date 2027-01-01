"""Is the hidden crowd the real one? Ranks the layer's crowd near failure against the real share of positions under water, by contract and day.

  python3 hidden_crowd.py STEPS.npz CENSUS.npz MODEL.pkl OUT.json
The layer never sees positions. The comparison is a plain past price move, which needs no model. Development data only (2025)."""
import sys,json,pickle,numpy as np,jax,jax.numpy as jnp
from scipy.stats import spearmanr,rankdata
from hidden import Data,ours,pad,bins,CH
f,cf,mf,out=sys.argv[1:5];D=Data(f);p=jax.tree.map(jnp.asarray,pickle.load(open(mf,'rb')));st,S=ours(p,D.C);NB=[0,.05,.12,.8];P=jnp.array(np.stack([(bins>a)&(bins<=b) for a,b in zip(NB[:-1],NB[1:])],-1),jnp.float32)
def step(S,q): S,_=st(S,q);return S,S[0][0]@P
fw=jax.jit(lambda S,X,F:jax.lax.scan(step,S,(X,F)));R=[]
for a in range(0,D.N,CH): S,r=fw(S,jax.tree.map(lambda q:pad(q,a),D.Z),pad(D.F,a));R.append(np.asarray(r)[:min(CH,D.N-a)])
R=np.concatenate(R).swapaxes(0,1);Z=np.load(cf,allow_pickle=True);d0=int(np.datetime64(str(Z['days'][0])).astype('datetime64[D]').astype(int));nd=len(Z['days']);M=np.full((nd,D.C,2,3),np.nan);px=np.full((nd,D.C),np.nan);A=np.load(f)['A']
for i in range(D.C):
    k=np.where(D.ok[i])[0];d=D.hr[i,k]//24-d0;j=k[np.r_[d[1:]!=d[:-1],True]];e=D.hr[i,j]//24-d0;q=(e>=0)&(e<nd);M[e[q],i]=R[i,j[q]];px[e[q],i]=A[i,j[q],4]
G=Z['S'].astype(float);T=G.sum(-1);cov=T/(T+Z['unknown']);edge=(np.arange(G.shape[-1])+int(Z['LO']))*.005;J={}
for sd in(0,1):
    sg=(-1,1)[sd];under=G[:,:,sd][...,edge>=0].sum(-1)/T[:,:,sd]
    for nm,x in(('crowd within 5% of failing',M[:,:,sd,0]),('crowd within 12% of failing',M[:,:,sd,:2].sum(-1)),('price move of the last 4 days',sg*np.r_[np.full((4,D.C),np.nan),px[4:]-px[:-4]])):
        q=np.isfinite(x)&np.isfinite(under)&(cov[:,:,sd]>.9)&(np.arange(nd)[:,None]>=45);a,b=rankdata(x[q]),rankdata(under[q]);dd=np.broadcast_to(np.arange(nd)[:,None],x.shape)[q];w=lambda v:v-np.bincount(dd,v)[dd]/np.bincount(dd)[dd];J[f"{('longs','shorts')[sd]} | {nm}"]=dict(n=int(q.sum()),rank=round(float(spearmanr(a,b)[0]),2),within_day=round(float(np.corrcoef(w(a),w(b))[0,1]),2))
json.dump(J,open(out,'w'),indent=1);[print(k,v) for k,v in J.items()]
