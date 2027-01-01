"""Post hoc, 2027-01-01, after the test results were seen: why does shock matching lose on epidemics?
    python epidemic_why.py CSV OUT
One constant shift of transmission would explain every lead of a forecast equally well, so its size would not depend on the lead. Independent weekly
shifts would make it fall like 1/sqrt(lead), and errors in reported cases like 1/lead. We measure the explaining shock per lead, the share of its
variance that is common to the leads of one forecast, and the error of each loss with and without the worst block."""
import sys,json,numpy as np,epidemic as E,epidemic_cert as C,jax,jax.numpy as jnp
def run(csv,level,seeds=3,steps=800):
    W,dates,_=E.load(csv,level);t,f,x0,o=E.build(W,dates);_,lo,hi=C.SPLIT['test'];ok=np.isfinite(o).all(1);Q=[i for i,d in enumerate(dates) if lo<=d<=hi and i+E.HOR<len(dates)];V=[]
    for b in [Q[i:i+13] for i in range(0,len(Q),13)]:
        tr=ok&(t+E.HOR<=b[0]-1)&(t>=12);mu,sd=f[tr].mean(0),f[tr].std(0)+1e-6;F=np.clip((f-mu)/sd,-5,5);G=lambda s:tuple(jnp.array(v[s],jnp.float32) for v in(F,x0,o))
        P,_=jax.vmap(lambda k:E.train(k,G(tr),'mae_clip',steps,4e-3,256))(jax.random.split(jax.random.PRNGKey(b[0]),seeds));V.append(C.explain(P,*G(np.isin(t,b)&ok)))
    v=np.concatenate(V);m=np.median(abs(v),0);h=np.arange(1,E.HOR+1);w=v[np.abs(v).max(1)<2.99];return dict(n=len(v),median_shock_by_lead=m.tolist(),slope=float(np.polyfit(np.log(h),np.log(m),1)[0]),corr_lead1_lead8=float(np.corrcoef(w[:,0],w[:,-1])[0,1]),corr_lead4_lead8=float(np.corrcoef(w[:,3],w[:,-1])[0,1]))
if __name__=='__main__':
    R={l:run(sys.argv[1],l) for l in('state','county')};json.dump(R,open(sys.argv[2],'w'),indent=1);print(json.dumps(R,indent=1))
