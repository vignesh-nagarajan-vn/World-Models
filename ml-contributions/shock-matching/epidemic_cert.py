"""Intervals through a real change of regime: weekly COVID-19 forecasts, calibrated on past blocks only.

    python epidemic_cert.py CSV OUT [--level state|county] [--split dev|test]
The point model is the strongest ordinary one (absolute error, clipped). Every 13 weeks it is refitted on the past. Its earlier out-of-sample
forecasts, as far as their outcomes are known by then, calibrate 90% intervals per lead. Only the score differs:
  shock     the shift of log transmission that explains the outcome, by bisection, pushed back through the renewal equation
  relative  error in log cases, the usual choice for epidemics
  output    error in cases, a constant width
"""
import json,time,argparse
import epidemic as E
import jax,jax.numpy as jnp,numpy as np
SPLIT={'dev':('2020-09-01','2020-12-01','2021-06-30'),'test':('2020-09-01','2021-07-01','2023-01-08')}       # first calibration block, first and last scored week
@jax.jit
def at(P,f,x0,d): return jnp.median(jax.vmap(lambda p:jax.vmap(lambda f,x,d:jax.vmap(lambda h,d:E.roll(p,f,x,0.,d)[h])(jnp.arange(E.HOR),d))(f,x0,d))(P),0)
def explain(P,f,x0,o):
    lo,hi=jnp.full(o.shape,-3.),jnp.full(o.shape,3.)
    for _ in range(16): m=(lo+hi)/2;up=at(P,f,x0,m)>=o;lo,hi=jnp.where(up,lo,m),jnp.where(up,m,hi)
    return np.array((lo+hi)/2)
def run(csv,level,split,seeds=3,steps=800):
    W,dates,names=E.load(csv,level);t,f,x0,o=E.build(W,dates);first,lo,hi=SPLIT[split];ok=np.isfinite(o).all(1);Q=[i for i,d in enumerate(dates) if first<=d<=hi and i+E.HOR<len(dates)];blocks=[Q[i:i+13] for i in range(0,len(Q),13)]
    past=[];rows=[]
    for b in blocks:
        a=b[0];tr=ok&(t+E.HOR<=a-1)&(t>=12);mu,sd=f[tr].mean(0),f[tr].std(0)+1e-6;F=np.clip((f-mu)/sd,-5,5);G=lambda s:tuple(jnp.array(v[s],jnp.float32) for v in(F,x0,o));P,_=jax.vmap(lambda k:E.train(k,G(tr),'mae_clip',steps,4e-3,256))(jax.random.split(jax.random.PRNGKey(a),seeds))
        te=np.isin(t,b)&ok;ft,xt,ot=G(te);y=np.array(at(P,ft,xt,jnp.zeros(ot.shape)));O=np.array(ot);v=explain(P,ft,xt,ot);S=dict(shock=abs(v),relative=abs(np.log(np.maximum(y,0)+E.FL)-np.log(O+E.FL)),output=abs(y-O))
        if dates[a]>=lo and past:
            known=np.concatenate([p['t'] for p in past])[:,None]+np.arange(1,E.HOR+1)<=a-1;r={}
            for m in S: s=np.concatenate([p[m] for p in past]);r[m]=np.array([np.sort(s[known[:,h],h])[min(known[:,h].sum()-1,int(np.ceil(.9*(known[:,h].sum()+1)))-1)] for h in range(E.HOR)])
            R=jnp.array(np.broadcast_to(r['shock'],O.shape),jnp.float32);I=dict(shock=(np.array(at(P,ft,xt,-R)),np.array(at(P,ft,xt,R))),relative=((y+E.FL)*np.exp(-r['relative'])-E.FL,(y+E.FL)*np.exp(r['relative'])-E.FL),output=(y-r['output'],y+r['output']));row=dict(block=dates[a],n=int(len(O)),level=float(O.mean()))
            for m,(l,u) in I.items(): l=np.maximum(l,0);c=(O>=l-1e-6)&(O<=u+1e-6);row[m]=dict(coverage=float(c.mean()),by_lead=c.mean(0).tolist(),width=float((u-l).mean()),median_width=float(np.median(u-l)),score=float(((u-l)+20*np.maximum(l-O,0)+20*np.maximum(O-u,0)).mean()))
            rows.append(row);print(row['block'],'cases',round(row['level'],1),{m:(round(row[m]['coverage'],3),round(row[m]['width'],1),round(row[m]['score'],1)) for m in I},flush=True)
        past.append(dict(S,t=t[te]))
    return rows
if __name__=='__main__':
    q=argparse.ArgumentParser();q.add_argument('csv');q.add_argument('out');q.add_argument('--level',default='state');q.add_argument('--split',default='dev');a=q.parse_args();t=time.time();R=run(a.csv,a.level,a.split)
    w=np.array([r['n'] for r in R],float);T={m:{k:float(np.average([r[m][k] for r in R],weights=w)) for k in('coverage','width','score')}|dict(worst=min(r[m]['coverage'] for r in R)) for m in('shock','relative','output')};json.dump(dict(level=a.level,split=a.split,blocks=R,total=T),open(a.out,'w'),indent=1);print(T,round(time.time()-t),'s')
