"""Build step files in batches that fit in memory, then pack contracts of similar length together.   python3 hidden_parts.py DAY_DIR CTX_DIR FIRST LAST CONTRACTS.txt OUT_PREFIX [BATCH] [CONTRACT_STEPS]
Calls hl_steps.py unchanged. Steps are right-aligned there, so the empty steps before a contract was listed are cut. That changes no prediction: a model does nothing on an empty step."""
import sys,os,subprocess,tempfile,numpy as np
day,ctx,a,b,cf,pre=sys.argv[1:7];nb=int(sys.argv[7]) if len(sys.argv)>7 else 12;size=float(sys.argv[8]) if len(sys.argv)>8 else 2.5e6;C=open(cf).read().split();here=os.path.dirname(os.path.abspath(__file__));L=[]
with tempfile.TemporaryDirectory(dir=os.path.dirname(pre) or '.') as T:
    for i in range(0,len(C),nb):
        open(f'{T}/c.txt','w').write('\n'.join(C[i:i+nb]));f=f'{T}/{i}.npz';r=subprocess.run([sys.executable,'-I','-W','ignore',f'{here}/hl_steps.py',day,ctx,f,a,b,f'{T}/c.txt'],capture_output=True,text=True)
        if not os.path.exists(f): print('batch',i,'failed',r.stderr[-300:]);continue
        z=np.load(f);L+=[(str(s),x[np.isfinite(x[:,0])]) for s,x in zip(z['s'],z['A'])];print('batch',i,(r.stdout.strip().splitlines() or ['no gap statistic, no contract is in the exchange file'])[-1][:110],flush=True)
L=sorted((x for x in L if len(x[1])>1),key=lambda x:-len(x[1]));i=j=0
while i<len(L):
    N=len(L[i][1]);n=max(int(size//N),1);P=L[i:i+n];A=np.full((len(P),N,9),np.nan)
    for k,(_,x) in enumerate(P): A[k,N-len(x):]=x
    np.savez_compressed(f'{pre}{j}.npz',A=A,s=np.array([s for s,_ in P]));print(f'{pre}{j}.npz',len(P),'contracts',N,'steps',flush=True);i+=n;j+=1
