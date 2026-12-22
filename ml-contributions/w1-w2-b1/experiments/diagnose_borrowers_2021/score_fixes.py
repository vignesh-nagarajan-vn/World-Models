import numpy as np,glob,sys
S=sys.argv[1]; sup=lambda a,b:np.abs(a-b).max(-1)
for p in('aave_v2','compound_v2'):
    fs=sorted(glob.glob(f'{S}/var/{p}_*.npz')); 
    if not fs: continue
    T={}; print('=====',p,len(fs),'windows; util sim',[round(float(np.load(f)['u_sim']),2) for f in fs],'real',[round(float(np.load(f)['u_star']),2) for f in fs])
    for f in fs:
        z=np.load(f); d=np.load(f.replace('/var','/diag')); y,m=z['true'],z['mass']
        for k in('frozen','base','U','S','R','USR'):
            v=d['frozen_V'] if k=='frozen' else z[k]; n=len(v); sp=np.mean([sup(v[a],v[b]) for a in range(n) for b in range(n) if a!=b]) if n>1 else 0
            T.setdefault(k,[]).append([sup(v,y).mean()/m,sup(np.median(v,0),y)/m,(sup(v,y).mean()-sp/2)/m,v[:,-1].mean()/y[-1],np.median(v[:,-1])/y[-1],sp/m])
    print('variant  per-run err | median-forecast err | proper score | mean mass/true | median mass/true | spread   (medians over windows in brackets)')
    for k,v in T.items(): print(f'{k:7s}',np.round(np.mean(v,0),2),np.round(np.median(v,0),2))
    b=np.array(T['frozen'])
    for k in('base','U','USR'): a=np.array(T[k])-b; print(k,'minus frozen, windows better: per-run',(a[:,0]<0).sum(),'median fc',(a[:,1]<0).sum(),'proper',(a[:,2]<0).sum(),'of',len(a))
