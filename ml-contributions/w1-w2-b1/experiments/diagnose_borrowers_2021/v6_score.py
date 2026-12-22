import numpy as np,glob,sys
S=sys.argv[1]; sup=lambda a,b:np.abs(a-b).max(-1)
for p in('aave_v2','compound_v2'):
    fs=sorted(glob.glob(f'{S}/v6/{p}_*.npz')); T={}; D={}
    for f in fs:
        z=np.load(f); b=np.load(f.replace('/v6','/var')); d=np.load(f.replace('/v6','/diag')); y,m=z['true'],z['mass']
        for k,v in(('frozen',d['frozen_V']),('v5',b['base']),('nocal',z['nocal']),('v6',z['v6']),('v6R',z['v6R'])):
            n=len(v); sp=np.mean([sup(v[a],v[c]) for a in range(n) for c in range(n) if a!=c]) if n>1 else 0
            T.setdefault(k,[]).append([sup(v,y).mean()/m,sup(np.median(v,0),y)/m,(sup(v,y).mean()-sp/2)/m,v[:,-1].mean()/y[-1],np.median(v[:,-1])/y[-1],sp/m])
        for k in('nocal','v6','v6R'): D.setdefault(k,[]).append(z[k+'_debt'])
    print('=====',p,len(fs),'windows\nvariant  per-run | median fc | proper | mean mass | median mass | spread')
    fz=np.array(T['frozen'])
    for k,v in T.items(): v=np.array(v); print(f'{k:7s}',np.round(v.mean(0),2),'better than frozen (per-run, median, proper):',(v[:,:3]<fz[:,:3]).sum(0))
    for k,v in D.items(): v=np.array(v).sum(0); print(f'{k:6s} debt kept after a month, >=$1M: sim {v[0]/v[2]:.2f} real {v[1]/v[2]:.2f} | <$1M: sim {v[3]/v[5]:.2f} real {v[4]/v[5]:.2f}')
