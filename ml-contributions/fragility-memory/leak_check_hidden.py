"""No attention rival may use anything of the running hour but its price.   leak_check_hidden.py STEPS.npz
Volume, open interest and liquidations of one hour are changed: no prediction of that hour may move, the next hour's must. Then the last price of an hour is changed:
no earlier prediction may move. Also times one training step."""
import sys,time,numpy as np,jax,jax.numpy as jnp,core,hidden_attn as A
D=A.Data(sys.argv[1]);B=A.B;a0=min(20000,D.N//2)
for name in('transformer','fpa'):
    p=A.init(name,jax.random.PRNGKey(0),14,10);p['c']['w']*=100;p['l'][0]['be']+=1;cut=lambda a:[x[a:a+B] for x in A.inputs(D)];fw=jax.jit(lambda p,S,X:A.run(name,p,S,*X));S=A.zero(D)
    for a in range(a0-4*B,a0,B): _,S=fw(p,S,cut(a))
    X=cut(a0);r,_=fw(p,S,X);fi=np.asarray(X[4]);c=int(np.argmax(fi.sum(0)));st=np.where(fi[:,c])[0];a,b=st[len(st)//2],st[len(st)//2+1];X2=list(X);X2[1]=X[1].at[a:b,c].add(3.);d=np.abs(np.asarray(fw(p,S,X2)[0]-r)[:,c]).max(-1);X3=list(X);X3[0]=X[0].at[b-1,c].add(3.);e=np.abs(np.asarray(fw(p,S,X3)[0]-r)[:,c]).max(-1)
    loss=lambda p,S,X,Y:(lambda z:((core.poisson(z[0],Y)).sum(),z[1]))(A.run(name,p,S,*X));u=core.adam(loss,b2=.99,clip=1.);m=jax.tree.map(jnp.zeros_like,p);Y=D.Yt[a0:a0+B];o=u(p,m,m,1,1e-3,S,X,Y);float(o[3]);t=time.time()
    for i in range(3): o=u(o[0],o[1],o[2],i+2,1e-3,S,X,Y);float(o[3])
    print(name,'hour of',b-a,'steps: change inside %.0e, next hour %.0e | last price: before it %.0e, at it %.0e | %s | training step %.2f s, %d contracts'%(d[a:b].max(),d[b:].max(),e[:b-1].max(),e[b-1],'PASS' if d[a:b].max()==0 and d[b:].max()>0 and e[:b-1].max()==0 and e[b-1]>0 else 'FAIL',(time.time()-t)/3,D.C))
