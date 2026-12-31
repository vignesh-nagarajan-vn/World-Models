"""Month-ahead cascade forecasts on MakerDAO and Liquity, protocols never used while the model or theory was built.

    python real.py BOOK_DIR --dev        2021 origins only (DEV_LO, DEV_HI), prints, writes nothing under results/
    python real.py BOOK_DIR --test       the frozen run: origins 2022-01-01 to 2024-12-02 (outcomes to 2024-12-30)
Everything a model sees at origin t is dated t or earlier, the impact slope included, except the realised collateral prices of the window,
which every model gets. The truth uses the slope of its own date.
"""
import numpy as np,pandas as pd,json,sys,os,glob,hashlib,datetime as dt,time,warnings
warnings.filterwarnings('ignore','All-NaN')
from core import Map
from conformal import quant,score,cqr
HERE=os.path.dirname(os.path.abspath(__file__));P=json.load(open(HERE+"/protocol.json"));P["train_steps"]=int(os.environ.get("STEPS",P["train_steps"]));H=P['horizon_days'];GRID=np.arange(1,51)/100.;ALPHA=P['alpha'];LMULT=float(os.environ.get('LMULT',1));THS=P['theta_grid'];MAIN_IV=P['main_interval'];MAIN_LAW=P['main_law']
def impact():
    sys.path.insert(0,HERE+'/../w1-w2-b1')
    import importlib.util as iu
    sp=iu.spec_from_file_location('xd',HERE+'/../w1-w2-b1/wmcredit/eval/exchange_depth.py');xd=iu.module_from_spec(sp);sp.loader.exec_module(xd);R=HERE+'/../w1-w2-b1/experiments/results/'
    f=xd.daily_L_phi(xd.load_depth(R+'d1_prices/depth_daily.csv.gz'),xd.eth_depth_by_day(R+'dex_panel/dex_daily.csv.gz'));s=pd.Series(f.L_phi.values,index=pd.to_datetime(f.date))
    s=s[~s.index.duplicated()].sort_index();s=s.rolling('30D').median();ix=pd.date_range('2019-11-01','2024-12-31');return s.reindex(ix).ffill().bfill()
class Data:
    def __init__(s,src,name,end):
        s.days=[os.path.basename(f)[:10] for f in sorted(glob.glob(src+'/*.npz'))];s.days=[d for d in s.days if d<=end];s.b={};s.px={};s.eth={};L=impact();s.L={}
        for d in s.days:
            z=np.load(f'{src}/{d}.npz')
            if name not in z or len(z[name])<100: continue
            s.b[d]=z[name];s.eth[d]=float(z[name+'_eth']);s.px[d]=z['maker_px'] if name=='maker' else np.array([s.eth[d]]);s.L[d]=float(L[pd.Timestamp(d)])*LMULT
        s.days=sorted(s.b);s.name=name
    def ret(s,a,b):
        """Per collateral: log return over the window and its lowest point, from daily protocol prices."""
        ds=[d for d in s.days if a<=d<=b];n=len(s.px[ds[-1]]);M=np.full((len(ds),n),np.nan)
        for i,d in enumerate(ds): M[i,:len(s.px[d])]=s.px[d]
        M=np.log(M/M[0]);return np.nan_to_num(M[-1]),np.nan_to_num(np.nanmin(M,0))
plus=lambda d,k:str(dt.date.fromisoformat(d)+dt.timedelta(k))
def pair(D,a,b):
    """What each position did from a to b: columns h0, own-collateral return, window low, log mass, agent-caused move of h, log mass ratio, gone."""
    A,B=D.b[a],D.b[b];r,lo=D.ret(a,b);c=A[:,7].astype(int);ib={int(k):i for i,k in enumerate(B[:,0])};j=np.array([ib.get(int(k),-1) for k in A[:,0]]);g=j<0;j0=np.where(g,0,j)
    dh=np.where(g,0,B[j0,1]-A[:,1]-r[c]);lm=np.where(g,0,np.log(np.maximum(B[j0,2],1e-9)/A[:,2])+0.);new=B[~np.isin(B[:,0],A[:,0])]
    return np.column_stack([A[:,1],r[c],lo[c],np.log(A[:,2]*D.eth[a]),dh,lm,g]),new
class Agents:
    """The learned layer: what a position does in the next month, resampled from the most similar past positions."""
    def __init__(s,T,seed=0,k=50,cap=150000):
        from sklearn.neighbors import KDTree
        rng=np.random.default_rng(seed);T=T[rng.permutation(len(T))[:cap]];s.w=np.array([1/.25,1/.25,1/3.]);s.T=T;s.t=KDTree(s.z(T));s.k=k
    def z(s,T): return np.column_stack([np.clip(T[:,0]+np.minimum(T[:,2],0),-1,2.5),np.clip(T[:,1],-1,1),T[:,3]])*s.w
    def draw(s,Q,rng,n):
        i=s.t.query(s.z(Q),k=s.k,return_distance=False);return [s.T[i[np.arange(len(Q)),rng.integers(0,s.k,len(Q))]] for _ in range(n)]
def forecast(D,a,b,ag,ent,rng,n):
    """n forecast books for day b made on day a: (h, m) pairs. ag None freezes every borrower; the liquidation rule still runs on the window low."""
    A=D.b[a];r,lo=D.ret(a,b);c=A[:,7].astype(int);h=A[:,1]+r[c];s=(A[:,1]+lo[c]>0)
    ethr=np.log(D.eth[b]/D.eth[a]);m=A[:,2]*np.exp(r[c]-ethr) if D.name=='maker' else A[:,2]
    coll=A[:,3]*A[:,5]*np.exp(r[c])/D.eth[b];mm=coll*np.minimum(1,1.13/A[:,6]) if D.name=='maker' else coll
    if ag is None: return [(h[s],mm[s])]
    Q=np.column_stack([A[:,1],r[c],lo[c],np.log(A[:,2]*D.eth[a])]);o=[]
    for t in ag.draw(Q,rng,n):
        k=t[:,6]<.5;hh=h[k]+t[k,4];q=A[k,2]*np.exp(t[k,5]);v=hh>0;o.append((np.r_[hh[v],ent[:,1]],np.r_[q[v],ent[:,2]]))
    return o
def features(D,a,b,L):
    """Inputs of the fully learned models: the same realised prices and today's exact thresholds, moved by those prices."""
    h,m=forecast(D,a,b,None,None,None,1)[0];x=L*m;M=x.sum();r,lo=D.ret(a,b);w=np.array([np.log(D.eth[b]/D.eth[a]),r[0],lo[0]])
    e=np.linspace(0,1.6,41);hi=np.histogram(h,bins=e,weights=x)[0];o=np.argsort(-x)[:256];return dict(cx=np.r_[M,x.max(),len(h)/1e4,w],agg=np.r_[M,(h*x).sum()/M,np.sqrt((h*h*x).sum()/M),x.max(),len(h)/1e4,w],hist=hi,H=np.r_[h[o],np.full(256-len(o),3.)],A=np.r_[x[o],np.zeros(256-len(o))],M=M,mp=Map(h,m,L))
def run(src,name,lo,hi,out,quick=False):
    t0=time.time();D=Data(src,name,plus(hi,H));ds=set(D.days);orig=[d for d in D.days if plus(d,H) in ds];first=orig[0]
    seqs=[d for i,d in enumerate(orig)];week=[d for d in orig if dt.date.fromisoformat(d).weekday()==0];test=[d for d in week if lo<=d<=hi]
    tr3=[d for i,d in enumerate(orig) if i%3==0];pr={};F={};Y={}
    for d in sorted(set(week)|set(tr3)):
        e=plus(d,H);pr[d]=pair(D,d,e) if d in week else None;F[d]=features(D,d,e,D.L[d]);B=D.b[e];Y[d]=(Map(B[:,1],B[:,2],D.L[e]),)
    norm={d:D.L[d]*D.b[d][:,2].sum() for d in F};truth={d:Y[d][0].excess(GRID)/norm[d] for d in F}
    print(name,len(orig),'origins',len(test),'test weeks',round(time.time()-t0),'s',flush=True)
    rows={};R=np.random.default_rng(0);years=sorted({d[:4] for d in week});nroll=P['rollouts'];ag=None;yr=None;mods={}
    cal=[d for d in week if d>=P['first_forecast'][name]]
    for d in cal:
        q=d[:4] if d[:4]>=lo[:4] else d[:7]                                # refit yearly in the test span, monthly before it to build calibration scores
        if q!=yr:
            past=[x for x in week if plus(x,H)<=d]
            if len(past)<8: continue
            ag=Agents(np.concatenate([pr[x][0] for x in past]));ent=pr[past[-1]][1];yr=q
        if ag is None: continue
        e=plus(d,H);L=D.L[d];bk=forecast(D,d,e,ag,ent,R,nroll);T=Y[d][0]
        # the forecast is one map: rollouts pooled with weight 1/n, so the certificate stays a single exact computation
        W=Map(np.concatenate([x[0] for x in bk]),np.concatenate([x[1] for x in bk])/len(bk),L);I=F[d]['mp'];tD=T.D(GRID);c,l1,ran=theorem_c(T,W)
        lam=W.lam(GRID);rows[d]=dict(y=truth[d],n=norm[d],hy=W.excess(GRID)/norm[d],ina=I.excess(GRID)/norm[d],per=Map(D.b[d][:,1],D.b[d][:,2],L).excess(GRID)/norm[d],r=W.radius(GRID,tD),sg={t:W.signed(GRID,T.excess(GRID),t) for t in THS},ri=I.radius(GRID,tD),W=W,I=I,lam=lam,mass=L*(W.V(GRID+.1)-W.V(GRID)),lamT=T.lam(GRID),
          tc=(c,l1,ran),sp=np.std([Map(*x,L).excess(GRID)/norm[d] for x in bk],0))
    print('hybrid done',len(rows),round(time.time()-t0),'s',flush=True)
    # fully learned models: every third day as an origin, refit yearly, all shocks
    if not quick:
        from learned import MLP,SetNet,gbm
        import bench_synth as S
        for y in sorted({d[:4] for d in test}):
            past=[x for x in tr3 if plus(x,H)<=y+'-01-01'];tt=[d for d in test if d[:4]==y];hh=lambda q:np.array([np.r_[F[x]['hist'],max(F[x]['M']-F[x]['hist'].sum(),0)] for x in q]);G=np.tile
            tb,td=np.repeat(np.arange(len(past)),50),G(GRID,len(past));eb,ed=np.repeat(np.arange(len(tt)),50),G(GRID,len(tt));ty=np.concatenate([truth[x] for x in past])
            ex=lambda q,b:np.array([F[x]['agg'] for x in q])[b];Xa,Xe=np.column_stack([td,ex(past,tb)]),np.column_stack([ed,ex(tt,eb)]);sh=lambda q,b,t:(lambda f:np.column_stack([f,f[:,1:]/np.array([F[x]['M'] for x in q])[b][:,None]]))(S.feats(hh(q),b,t));Xh,Xg=np.column_stack([sh(past,tb,td),Xa]),np.column_stack([sh(tt,eb,ed),Xe])
            grp=np.array([int(x[:4])*12+int(x[5:7]) for x in past]);o={'gbm_agg':gbm(Xa,ty).predict(Xe),'gbm_hist':gbm(Xh,ty).predict(Xg),'mlp_hist':MLP(steps=P['train_steps']).fit(Xh,ty,grp[tb]).predict(Xg)}
            st=lambda q,k:np.array([F[x][k] for x in q]);N=SetNet(steps=P['train_steps']).fit(st(past,'H'),st(past,'A'),tb,td,ty,st(past,'cx'),grp[tb]);o['set']=N.predict(st(tt,'H'),st(tt,'A'),eb,ed,st(tt,'cx'))
            for k,v in o.items():
                for i,d in enumerate(tt): rows[d][k]=np.clip(v.reshape(-1,50)[i],0,None)
            print(y,len(past),'training origins',round(time.time()-t0),'s',flush=True)
    return analyse(name,rows,test,out)
def past_score(rows,past,t):
    """Interval score the family with share t would have had on past forecasts: how theta is chosen, never on the test weeks."""
    q=quant(np.concatenate([np.maximum(np.maximum(rows[x]['sg'][t][0],-rows[x]['sg'][t][1]),0) for x in past]),ALPHA)
    return np.mean([score(rows[x]['y'],np.maximum(rows[x]['W'].band(GRID,-q,t)/rows[x]['n'],0),rows[x]['W'].band(GRID,q,t)/rows[x]['n'],ALPHA).mean() for x in past])
def crps(z,y):
    """CRPS of equally weighted draws z (last axis) against y."""
    z=np.sort(z,-1);n=z.shape[-1];return abs(z-y[:,None]).mean(-1)-(z*(2*np.arange(1,n+1)-n-1)).sum(-1)/n**2
def boot(x,rng=None,batch=19):
    """Mean and 95% t-interval on batch means. Weekly origins overlap by four weeks and drift, so batches are long: in simulation this
    covers 94% with overlap only and 92% with strong persistence, where an 8-week block bootstrap covers 89% and 77%."""
    from scipy.stats import t
    k=max(3,len(x)//batch);b=np.array([c.mean() for c in np.array_split(x,k)]);h=t.ppf(.975,k-1)*b.std(ddof=1)/np.sqrt(k);m=x.mean();return [float(m),float(m-h),float(m+h)]
def theorem_c(T,W,a=.01,b=.5,st=.001):
    """Both sides of Theorem C, exactly: c brackets the truth at every shock in the range, and the step functions are integrated between cuts."""
    g=np.arange(a-st,b+1.5*st,st);c=float(W.radius(g,T.D(g)).max())+st;q=np.unique(np.clip(np.r_[T.A,W.A,a,b],a,b));m=(q[1:]+q[:-1])/2
    U=lambda x:max(float(T.D(x)),float(W.D(x)));return c,float((np.diff(q)*abs(T.excess(m)-W.excess(m))).sum()),U(b)-U(a-c)
def analyse(name,rows,test,out):
    from scipy.stats import spearmanr,rankdata
    rng=np.random.default_rng(0);test=[d for d in test if d in rows];Z=lambda k:np.array([rows[d][k] for d in test]);y=Z('y');res={'protocol':name,'test_weeks':len(test)}
    names={'hy':'Exact rules, learned agents','ina':'Exact rules, frozen agents','per':'Exact rules, unchanged book','gbm_agg':'Boosted trees, aggregates','gbm_hist':'Boosted trees, threshold histogram','mlp_hist':'Smooth network, threshold histogram','set':'Set encoder, 256 largest positions'}
    err={'No cascade':y};err.update({v:abs(Z(k)-y) for k,v in names.items() if k in rows[test[0]]});hy=err[names['hy']]
    res['point']={k:dict(error=float(v.mean()),worst_shock=float(v.max(1).mean()),hybrid_minus_it=boot((hy-v).mean(1),rng)) for k,v in err.items()}
    # rolling calibration: only outcomes already observed at the origin
    al=sorted(rows);IV={k:[] for k in('Shock-space (ours)','Shock-space, signed (ours)','Shock-space, per shock (ours)','Constant width','Constant width, per shock','Scaled by 1/(1-lambda)','Scaled by rollout spread','Conformal quantile regression')};cert=[];prop=[];cr={k:[] for k in('Shock-space law (ours)','Shock-space law, per shock (ours)','Additive error law','Additive error law, per shock','Point forecast')};g1=lambda r:1/np.clip(1-r['lam'],.05,1);g2=lambda r:.005+r['sp']
    X=lambda ds:np.concatenate([np.column_stack([GRID,rows[x]['hy'],rows[x]['lam'],rows[x]['mass'],rows[x]['sp'],np.full(50,rows[x]['n'])]) for x in ds]);cq=None;yq=ym=None;used={}
    for d in test:
        past=[x for x in al if plus(x,H)<=d];r=rows[d];C=lambda f:quant(np.concatenate([f(rows[x]) for x in past]),ALPHA);W=r['W'];n=r['n']
        if d[:7]!=ym: ym=d[:7];TH=min(THS,key=lambda t:past_score(rows,past,t));used[d]=TH
        bd=lambda c:W.band(GRID,c,TH)/n
        u,l=(np.concatenate([rows[x]['sg'][TH][i] for x in past]) for i in(0,1));q=quant(np.maximum(np.maximum(u,-l),0),ALPHA);cert.append(bd(q)-bd(-q));IV['Shock-space (ours)'].append((bd(-q),bd(q)))
        IV['Shock-space, signed (ours)'].append((bd(-quant(-l,ALPHA/2)),bd(quant(u,ALPHA/2))))
        z=np.quantile(np.clip(0,u,np.maximum(u,l)),(np.arange(99)+.5)/99);law=np.clip((W.excess(GRID[:,None]+z)+TH*z)/n,0,None);prop.append(abs(law-r['hy'][:,None]).mean(1))
        ad=r['hy'][:,None]+np.quantile(np.concatenate([rows[x]['y']-rows[x]['hy'] for x in past]),(np.arange(99)+.5)/99)
        for k,v in(('Shock-space law (ours)',law),('Additive error law',np.clip(ad,0,None)),('Point forecast',r['hy'][:,None])): cr[k].append(crps(v,r['y']))
        us,ls=(np.stack([rows[x]['sg'][TH][i] for x in past]) for i in(0,1));qs=np.array([quant(v,ALPHA) for v in np.maximum(np.maximum(us,-ls),0).T]);IV['Shock-space, per shock (ours)'].append((bd(-qs),bd(qs)))
        zs=np.quantile(np.clip(0,us,np.maximum(us,ls)),(np.arange(99)+.5)/99,axis=0).T;cr['Shock-space law, per shock (ours)'].append(crps(np.clip((W.excess(GRID[:,None]+zs)+TH*zs)/n,0,None),r['y']))
        ds_=np.stack([rows[x]['y']-rows[x]['hy'] for x in past]);es=np.array([quant(v,ALPHA) for v in abs(ds_).T]);IV['Constant width, per shock'].append((r['hy']-es,r['hy']+es))
        cr['Additive error law, per shock'].append(crps(np.clip(r['hy'][:,None]+np.quantile(ds_,(np.arange(99)+.5)/99,axis=0).T,0,None),r['y']))
        e=C(lambda r:abs(r['hy']-r['y']));IV['Constant width'].append((r['hy']-e,r['hy']+e))
        for k,g in(('Scaled by 1/(1-lambda)',g1),('Scaled by rollout spread',g2)): e=C(lambda r:abs(r['hy']-r['y'])/g(r));IV[k].append((r['hy']-e*g(r),r['hy']+e*g(r)))
        if d[:7]!=yq: yq=d[:7];ca=past[1::2];fi=past[::2];mk=lambda t:cqr(X(fi),np.concatenate([rows[x]['y'] for x in fi]),X(ca),np.concatenate([rows[x]['y'] for x in ca]),t,ALPHA);mo=[x for x in test if x[:7]==yq];lo,hi=mk(X(mo));cq={x:(lo[50*i:50*i+50],hi[50*i:50*i+50]) for i,x in enumerate(mo)}
        IV['Conformal quantile regression'].append(cq[d])
    res['theta']=used;cert=np.array(cert);prop=np.array(prop);cr={k:np.array(v) for k,v in cr.items()};res['crps']={k:dict(crps=float(v.mean()),ours_minus_it=boot((cr[MAIN_LAW]-v).mean(1))) for k,v in cr.items()};res['intervals']={};top=1.5;sc={}
    for k,v in IV.items(): l,h=(np.clip(np.array([x[i] for x in v]),0,top) for i in(0,1));sc[k]=score(np.minimum(y,top),l,h,ALPHA);res['intervals'][k]=dict(score=float(sc[k].mean()),coverage=float(((l-1e-9<=y)&(np.minimum(y,top)<=h+1e-9)).mean()),width=float((h-l).mean()))
    for k in sc: res['intervals'][k].update(ours_minus_it=boot((sc[MAIN_IV]-sc[k]).mean(1)))
    # which signal says when to trust a forecast
    lam=Z('lam');sig={'Propagated shock error (ours)':prop,'Certificate width (ours)':cert,'lambda':lam,'1/(1-lambda)':1/np.clip(1-lam,.05,None),'Mass within 10%':Z('mass'),'Rollout spread':Z('sp'),'Predicted size':Z('hy')}
    def aurc(e,s): o=np.argsort(s,kind='stable');return float((np.cumsum(e[o])/np.arange(1,len(e)+1)).mean())
    E=hy.ravel();best=aurc(E,E);rnd=E.mean();nw=len(test);bl=min(19,nw//2);st=rng.integers(0,nw-bl+1,(1000,int(np.ceil(nw/bl))));bx=(st[...,None]+np.arange(bl)).reshape(1000,-1)[:,:nw];res['trust']={}
    au=lambda e,s:(aurc(e,s)-aurc(e,e))/(e.mean()-aurc(e,e))
    for k,s in sig.items(): df=[au(hy[b].ravel(),prop[b].ravel())-au(hy[b].ravel(),s[b].ravel()) for b in bx[:400]];res['trust'][k]=dict(spearman=float(spearmanr(s.ravel(),E)[0]),excess_risk=(aurc(E,s.ravel())-best)/(rnd-best),ours_minus_it=[float(np.quantile(df,.025)),float(np.quantile(df,.975))])
    # theory: average against worst shock, by criticality of the true book
    tc=Z('tc');c=tc[:,0];n=Z('n');lt=np.quantile(Z('lamT'),.9,axis=1);A,Wm=tc[:,1]/.49/c,(hy*n[:,None]).max(1)/c;t=np.digitize(lt,[.5,1.]);res['theory']=dict(theorem_C_holds=float((tc[:,1]<=c*tc[:,2]*(1+1e-9)).mean()),ratio_to_bound=[float(x) for x in np.quantile(tc[:,1]/(c*tc[:,2]),[.5,1])],radius_median=float(np.median(c)),regimes=[dict(regime=g,weeks=int((t==i).sum()),average_amplification=float(np.median(A[t==i])) if (t==i).any() else None,worst_amplification=float(np.median(Wm[t==i])) if (t==i).any() else None) for i,g in enumerate(('lambda<0.5','0.5 to 1','lambda>=1'))],spearman_average_lambda=float(spearmanr(A,lt)[0]),spearman_worst_lambda=float(spearmanr(Wm,lt)[0]))
    res['series']={d:dict(error={k:float(v[i].mean()) for k,v in err.items()},radius=float(c[i]),lam=float(lt[i])) for i,d in enumerate(test)}
    if out: json.dump(res,open(out,'w'),indent=1)
    print(json.dumps({k:v for k,v in res.items() if k!='series'},indent=1));return res
if __name__=='__main__':
    src=sys.argv[1];dev='--dev' in sys.argv;quick='--quick' in sys.argv
    if not dev: 
        h=hashlib.sha256(open(HERE+'/protocol.json','rb').read()).hexdigest()[:16];print('protocol',h)
    for nm in(['maker','liquity'] if '--only' not in sys.argv else [sys.argv[sys.argv.index('--only')+1]]):
        lo,hi=(os.environ.get('DEV_LO','2021-07-01'),os.environ.get('DEV_HI','2021-11-29')) if dev else ('2022-01-01','2024-12-02');sfx='' if LMULT==1 else f'_L{LMULT:g}'
        run(src,nm,lo,hi,None if dev else f'{HERE}/results/real_{nm}{sfx}.json',quick)
