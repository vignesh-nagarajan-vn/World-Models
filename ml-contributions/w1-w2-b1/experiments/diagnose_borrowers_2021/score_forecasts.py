import numpy as np,glob,sys
S=sys.argv[1]
sup=lambda a,b:np.abs(a-b).max(-1)
B=['<100k','100k-1M','1-10M','>10M']
for p in ('aave_v2','compound_v2'):
    fs=sorted(glob.glob(f'{S}/{p}_*.npz')); print('=====',p,len(fs),'windows')
    M={}; beh=[]
    for f in fs:
        z=np.load(f); y,m=z['true_V'],z['mass']
        for k in ('frozen','learned','small_only','big_only'):
            v=z[k+'_V']; R=len(v); per=sup(v,y).mean()/m; mean=sup(v.mean(0),y)/m
            spread=np.mean([sup(v[a],v[b]) for a in range(R) for b in range(R) if a!=b])/m if R>1 else 0
            M.setdefault(k,[]).append([per,mean,per-spread/2,v[:,-1].mean()/y[-1],spread])
        p0=z['p0'];d0=(z['D0']*p0).sum(1); c0=(z['C0']*p0).sum(1); idx=z['idx']; q=np.digitize(d0,[1e5,1e6,1e7])
        # value at fixed initial prices so that only actions (and interest) move it
        d1=np.where(idx>=0,(z['D1'][idx]*p0).sum(1),0.); c1=np.where(idx>=0,(z['C1'][idx]*p0).sum(1),0.)
        ds=(z['learned_D']*p0).sum(2); cs=(z['learned_C']*p0).sum(2)
        for b in range(4):
            w=q==b
            if not w.any(): continue
            moved=lambda x,x0:(np.abs(x/x0-1)>.05).mean(-1).mean()
            beh.append([b,w.sum(),moved(d1[w],d0[w]),moved(ds[:,w],d0[w]),(d1[w]<.02*d0[w]).mean(),(ds[:,w]<.02*d0[w]).mean(),
              d1[w].sum()/d0[w].sum(),ds[:,w].sum(1).mean()/d0[w].sum(),c1[w].sum()/c0[w].sum(),cs[:,w].sum(1).mean()/c0[w].sum(),
              np.abs(d1[w]-d0[w]).sum()/d0[w].sum(),np.abs(ds[:,w]-d0[w]).sum(1).mean()/d0[w].sum(),d0[w].sum()/d0.sum(), np.abs(ds[:,w]-d1[w]).sum(1).mean()/d0[w].sum()])
    print('variant      per-run err | err of mean forecast | proper score | end mass/true | spread')
    for k,v in M.items(): print(f'{k:11s}',np.round(np.mean(v,0),3))
    d=np.array(M['learned'])-np.array(M['frozen']); print('learned-frozen per window: per-run',np.round(d[:,0],2),'\n   proper',np.round(d[:,2],2))
    beh=np.array(beh); print('bucket n share | moved>5% real sim | closed real sim | debt x real sim | coll x real sim | abs debt change real sim | sim-vs-real')
    for b in range(4):
        r=beh[beh[:,0]==b]
        if len(r): a=r.mean(0); print(f'{B[b]:8s} {a[1]:6.0f} {a[12]:.2f} | {a[2]:.2f} {a[3]:.2f} | {a[4]:.2f} {a[5]:.2f} | {a[6]:.2f} {a[7]:.2f} | {a[8]:.2f} {a[9]:.2f} | {a[10]:.2f} {a[11]:.2f} | {a[13]:.2f}')
