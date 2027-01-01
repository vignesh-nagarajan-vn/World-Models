"""Two higher learning rates for discrete2.py, on the same training, validation and test sets: 18 more settings per rival, one more for the exact residual.
    python discrete3.py L METHOD OUT
summarize.py merges both files and keeps the setting with the lower validation error."""
import sys,json,numpy as np
import discrete2 as X
if __name__=='__main__':
    L,m,out=sys.argv[1:];X.LR=(1.6e-2,6.4e-2) if m in X.W else (6.4e-2,)                       # cell() always adds 1.6e-2 for the exact residual: a repeat
    r=X.cell(float(L),m);json.dump(r,open(out,'w'),indent=1);print(L,m,'clean',np.mean(r['clean']).round(4),'setting',r['setting'],'val',min(r['val'].values()))
