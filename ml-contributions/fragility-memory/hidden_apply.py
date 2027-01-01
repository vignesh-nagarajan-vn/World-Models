"""Apply every fitted model to contracts or periods it was not fitted on. Nothing is refitted.

  python3 hidden_apply.py STEPS.npz SCORE_FROM SCORE_TO RUN_DIR OUT_DIR [hz=HOURS] [share=I/N] [only=PREFIX]
  python3 hidden_apply.py split STEPS.npz OUT_PREFIX CONTRACT_STEPS     contracts of similar length share a file, which saves memory; uses step counts only"""
import sys,os,glob,pickle,time,numpy as np
if __name__=='__main__' and sys.argv[1]=='split':
    f,pre,size=sys.argv[2],sys.argv[3],float(sys.argv[4]);z=np.load(f);A,s=z['A'],z['s'];k=np.isfinite(A[...,0]).sum(1);o=np.argsort(-k);o=o[k[o]>1];i=j=0
    while i<len(o):
        n=max(int(size//k[o[i]]),1);c=o[i:i+n];N=max(np.where(np.isfinite(A[q,:,0]))[0].max() for q in c)+1;np.savez_compressed(f'{pre}{j}.npz',A=A[c,:N],s=s[c]);print(f'{pre}{j}.npz',len(c),'contracts',N,'steps');i+=n;j+=1
    sys.exit()
if __name__=='__main__':
    from hidden import Data,H,save,predict
    from hidden_attn import whole
    f,S0,S1,run,out=sys.argv[1:6];o=dict(a.split('=') for a in sys.argv[6:]);i,n=map(int,o.get('share','0/1').split('/'));G=[g for g in sorted(glob.glob(f"{run}/{o.get('only','')}*.pkl")) if not os.path.exists(f'{out}/{os.path.basename(g)[:-4]}.npz')][i::n];hz=int(o.get('hz',1));t=time.time();D=Data(f,hz) if G else None
    for g in G:
        tag=os.path.basename(g)[:-4];name=tag.split('_')[0];p=pickle.load(open(g,'rb'));save(D,whole(name,p,D) if name in('transformer','fpa') else predict(D,name,p),H(S0),H(S1),f'{out}/{tag}.npz');print(out,tag,'done %.0f s'%(time.time()-t),flush=True)
