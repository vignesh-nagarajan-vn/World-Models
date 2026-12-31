"""A second domain with published rules: threshold contagion on networks (bank runs, blackouts, adoption). Heterogeneous interacting
agents, the exact rule, noisy thresholds. The same theorem applies with the state in {0,1}^n and the same code path for intervals."""
import numpy as np,json
from conformal import quant,score,cqr
def graph(rng,n,kind):
    if kind=='er': A=rng.random((n,n))<6/n
    elif kind=='blocks': g=np.arange(n)*4//n;A=rng.random((n,n))<np.where(g[:,None]==g,20/n,1.3/n)
    else:                                                               # preferential attachment
        A=np.zeros((n,n),bool);deg=np.ones(n)
        for i in range(3,n): j=rng.choice(i,3,replace=False,p=deg[:i]/deg[:i].sum());A[i,j]=True;deg[j]+=1
    A=np.triu(A|A.T,1);A=A|A.T;return A
def run(W,th,mass,U,T=None):
    """Active share under shock u for every u in U: node i fires once u + sum_j W_ij x_j >= th_i."""
    x=np.zeros((len(U),len(th)));t=0
    while True:
        y=((U[:,None]+x@W.T)>=th-1e-12).astype(float);t+=1
        if (y==x).all() or t==T: return y@mass
        x=y
def main():
    U=np.linspace(0,.6,61);z0=.03;out={};ok=[];rows=[]
    for kind in('er','blocks','pa'):
        for s in range(160):
            rng=np.random.default_rng(1000*'er blocks pa'.split().index(kind)+s);n=300;A=graph(rng,n,kind);c=rng.uniform(.2,1.);W=c*A/np.maximum(A.sum(1,keepdims=True),1)
            th=rng.beta(4,rng.uniform(3,8),n)+.05;mass=rng.dirichlet(np.ones(n)*.5);z=z0*rng.uniform(.3,1);tn=th+rng.uniform(-z,z,n)
            fine=np.linspace(-.15,.75,361);M=run(W,tn,mass,fine);Y=run(W,th,mass,U);D=lambda u:np.interp(u,fine,M)
            for T in(1,2,4,None): a=run(W,tn,mass,U-z,T);b=run(W,th,mass,U,T);d=run(W,tn,mass,U+z,T);ok.append(((a<=b+1e-12)&(b<=d+1e-12)).mean())
            V=(np.arange(600)+.5)/1000;e=np.array([-z,.6]);p,q=run(W,th,mass,e),run(W,tn,mass,e);avg=abs(run(W,th,mass,V)-run(W,tn,mass,V)).mean()*.6;rng_=max(p[1],q[1])-max(p[0],q[0])
            up=np.array([fine[min(np.searchsorted(M,y-1e-9),360)]-u for y,u in zip(Y,U)]);dn=np.array([u-fine[max(np.searchsorted(M,y+1e-9,side='right')-1,0)] for y,u in zip(Y,U)]);r=np.maximum(np.maximum(up,dn),0)
            slope=(D(U+.02)-D(U-.02))/.04
            rows.append(dict(kind=kind,Y=Y,P=D(U),r=r,M=M,sl=slope,c=c,avg=avg,bound=z*rng_,z=z))
        print(kind,flush=True)
    a=.1;fine=np.linspace(-.15,.75,361);n=len(rows);perm=np.random.default_rng(7).permutation(n);res={k:[] for k in('Shock-space (ours)','Shock-space, per shock (ours)','Constant width','Constant width, per shock','Scaled by local slope','Conformal quantile regression')};cov={k:[] for k in res};wid={k:[] for k in res}
    for f in range(5):                                                   # systems, not shocks, are split
        te=perm[f::5];rest=np.setdiff1d(perm,te);fi,ca=rest[::2],rest[1::2];cat=lambda k,ix:np.concatenate([rows[i][k] for i in ix]);X=lambda ix:np.column_stack([np.tile(U,len(ix)),cat('P',ix),cat('sl',ix),np.repeat([rows[i]['c'] for i in ix],61)])
        y=cat('Y',te);p=cat('P',te);iv={};al=rest
        q=quant(cat('r',al),a);iv['Shock-space (ours)']=(np.concatenate([np.interp(U-q,fine,rows[i]['M']) for i in te]),np.concatenate([np.interp(U+q,fine,rows[i]['M']) for i in te]))
        mat=lambda k,ix:np.stack([rows[i][k] for i in ix]);qs=np.tile([quant(v,a) for v in mat('r',al).T],(len(te),1)).ravel();es=np.tile([quant(v,a) for v in abs(mat('Y',al)-mat('P',al)).T],(len(te),1)).ravel()
        UU=np.tile(U,len(te));lk=lambda u:np.concatenate([np.interp(u[61*j:61*j+61],fine,rows[i]['M']) for j,i in enumerate(te)]);iv['Shock-space, per shock (ours)']=(lk(UU-qs),lk(UU+qs));iv['Constant width, per shock']=(p-es,p+es)
        e=quant(abs(cat('Y',al)-cat('P',al)),a);iv['Constant width']=(p-e,p+e);g=lambda ix:.02+cat('sl',ix);e=quant(abs(cat('Y',al)-cat('P',al))/g(al),a);iv['Scaled by local slope']=(p-e*g(te),p+e*g(te))
        iv['Conformal quantile regression']=cqr(X(fi),cat('Y',fi),X(ca),cat('Y',ca),X(te),a)
        for k,(l,h) in iv.items(): l,h=np.clip(l,0,1),np.clip(h,0,1);res[k].append(score(y,l,h,a).reshape(len(te),61).mean(1));cov[k].append(((l-1e-9<=y)&(y<=h+1e-9)).mean());wid[k].append((h-l).mean())
    S={k:np.concatenate(v) for k,v in res.items()};b=S['Shock-space, per shock (ours)'];rb=np.random.default_rng(1)
    out={'systems':n,'bracket_holds':float(np.mean(ok)),'average_error_over_bound_max':float(max(r['avg']/r['bound'] for r in rows)),'intervals':{k:dict(interval_score=float(S[k].mean()),coverage=float(np.mean(cov[k])),width=float(np.mean(wid[k])),ours_minus_it=[float((b-S[k]).mean())]+[float(x) for x in np.quantile([(b-S[k])[rb.integers(0,n,n)].mean() for _ in range(4000)],[.025,.975])]) for k in S}}
    json.dump(out,open('results/network.json','w'),indent=1);print(json.dumps(out,indent=1))
if __name__=='__main__': main()
