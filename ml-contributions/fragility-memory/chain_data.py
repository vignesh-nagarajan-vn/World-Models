"""Daily totals and the TRUE liquidation map of each MakerDAO collateral type (0-23) and Liquity v1 (24).   chain_data.py BOOK_DIR OUT.npz END

BOOK_DIR holds one file per day with every open position (id, log distance to liquidation, debt), built by ../backward-error-bench.
P price, B total debt, L share of yesterday's debt whose liquidation price was crossed by today's price, T true share at risk for each drop in DEL.
The models see P, B and L only. T is the ground truth they are scored on. Days on or after END are not read."""
import sys,numpy as np,glob,os;from concurrent.futures import ProcessPoolExecutor
DEL=np.array([.02,.05,.1,.15,.2,.3,.4,.5,.7]);NI=25
def one(f):
    z=np.load(f);P=np.full(NI,np.nan);B=np.full(NI,np.nan);T=np.full((NI,len(DEL)),np.nan);n=np.zeros(NI);bk=[]
    for nm,off in(('maker',0),('liquity',24)):
        if nm not in z or len(z[nm])<5: continue
        b=z[nm];px=z['maker_px'] if off==0 else np.array([float(z['liquity_eth'])])
        for i in range(len(px)):
            q=b[b[:,7]==i]
            if len(q)<15 or not np.isfinite(px[i]): continue
            k=off+i
            if k>=NI: continue
            P[k]=px[i];B[k]=q[:,4].sum();n[k]=len(q);T[k]=[(q[q[:,1]<-np.log(1-d),4]).sum()/B[k] for d in DEL];bk.append((k,q[:,[0,1,4]]))
    return os.path.basename(f)[:10],P,B,T,n,bk
if __name__=='__main__':
    src,out,END=sys.argv[1:4];F=[f for f in sorted(glob.glob(src+'/*.npz')) if os.path.basename(f)[:10]<END];R=list(ProcessPoolExecutor(4).map(one,F,chunksize=40));D=np.array([r[0] for r in R]);P=np.stack([r[1] for r in R],1);B=np.stack([r[2] for r in R],1);T=np.stack([r[3] for r in R],1);N=np.stack([r[4] for r in R],1);L=np.zeros_like(P)
    for t in range(1,len(R)):
        prev=dict(R[t-1][5])
        for k in range(NI):
            if k in prev and np.isfinite(P[k,t]) and np.isfinite(P[k,t-1]): r=np.log(P[k,t]/P[k,t-1]);q=prev[k];L[k,t]=q[q[:,1]+r<0,2].sum()/q[:,2].sum()
    np.savez_compressed(out,D=D,P=P,B=B,T=T,N=N,L=L,DEL=DEL);print(P.shape,D[0],D[-1],'markets with 100+ days',(np.isfinite(P).sum(1)>100).sum(),'loss days',(L>1e-3).sum())
