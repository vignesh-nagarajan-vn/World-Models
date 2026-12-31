"""90% intervals for cascade outcomes. Ours calibrates how large a shock error explains past misses; the others calibrate the misses."""
import numpy as np
from sklearn.ensemble import RandomForestRegressor as RF
def quant(s,a):
    s=np.sort(s);k=int(np.ceil((len(s)+1)*(1-a)))-1; return s[k] if k<len(s) else np.inf
def score(y,lo,hi,a): return (hi-lo)+2/a*np.maximum(lo-y,0)+2/a*np.maximum(y-hi,0)
def cqr(Xf,yf,Xc,yc,Xt,a,seed=0,trees=200):
    """Conformalized quantile regression on a quantile forest: one training outcome drawn per leaf and tree gives the conditional law.
    Gradient-boosted quantiles are not used: when the target quantile sits at the outcome's bound (0 or 1 here, often exactly) every
    gradient is equal, no tree splits, and the baseline returns the whole range. That was seen in a first run and is not a fair rival."""
    f=RF(trees,min_samples_leaf=10,max_features=.7,random_state=seed,n_jobs=2).fit(Xf,yf);rng=np.random.default_rng(seed);L=f.apply(Xf);p=rng.permutation(len(yf));tab=[]
    for t in range(trees): v=np.zeros(L[:,t].max()+1);v[L[p,t]]=yf[p];tab.append(v)
    def q(X): l=f.apply(X);return np.quantile(np.stack([tab[t][l[:,t]] for t in range(trees)]),[a/2,1-a/2],axis=0)
    c,t=q(Xc),q(Xt);e=quant(np.maximum(c[0]-yc,yc-c[1]),a);return t[0]-e,t[1]+e
