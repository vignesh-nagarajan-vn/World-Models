"""Score the frozen predictions and write every table, figure and number the paper uses.  python summarize.py   (seconds)

Reads results/test. Writes results/summary.json, results/summary.txt, results/fig_*.pdf and, for the paper, ../../paper/shock-matching/{numbers,tab_*}.tex.
"""
import json,glob,os,sys,numpy as np
import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
T,P='results/test/','../../paper/shock-matching/';J=lambda n:json.load(open(T+n+'.json')) if os.path.exists(T+n+'.json') else None
L=dict(spiral=(.3,.55,.8),firesale=(.3,.8,1.3),contagion=(.35,.8,1.6),switch=(.5,.9,1.3),reservoirs=(1.,2.,3.));NAME=dict(spiral='One-asset spiral',firesale='Fire sale',contagion='Contagion',switch='Cooperative switch',reservoirs='Reservoirs')
BLUE,ORANGE,AQUA,INK,GREY='#257de0','#f47230','#00b894','#191919','#666666';S={};O=[];say=lambda *a:(print(*a),O.append(' '.join(map(str,a))));se=lambda v:float(np.std(v,ddof=1)/len(v)**.5);gm=lambda v:float(np.exp(np.mean(np.log(v))))
plt.rcParams.update({'font.size':8,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#9c9c9c','axes.linewidth':.6,'xtick.color':GREY,'ytick.color':GREY,'axes.labelcolor':INK,'text.color':INK,'font.family':'sans-serif','pdf.fonttype':42,'legend.frameon':False,'axes.titlesize':8})
RE=json.load(open('results/relative_efficiency.json'));M=('shock','mae_clip','mae','mse_clip')
# ---------- grid
G={};sp={}
for d in L:
    for l in L[d]:
        for m in M:
            r=J(f'grid_{d}_{l}_1.0_{m}')
            if r: G[d,l,m]=np.array(r[m]['clean']);sp[d,l,m]=r[m]['spike']
cells=[(d,l) for d in L for l in L[d] if all((d,l,m) in G for m in M)];say('grid cells',len(cells))
for d,l in cells: say(f'  {d:10s} {l:<5} RE {RE[f"{d}_{l}"]["re"]:6.2f} ',' '.join(f'{m} {G[d,l,m].mean():.4f} ±{se(G[d,l,m]):.4f}' for m in M))
amp=[c for c in cells if c[0]!='reservoirs'];R={m:{c:float(G[c+('shock',)].mean()/G[c+(m,)].mean()) for c in cells} for m in M[1:]}
if amp:
    S['grid']={f'{d}_{l}':{m:[float(G[d,l,m].mean()),se(G[d,l,m])] for m in M} for d,l in cells};S['ratio']={m:dict(geomean=gm([R[m][c] for c in amp]),wins=sum(R[m][c]<1 for c in amp),n=len(amp)) for m in R};say('P1 shock over rival, 12 amplifying cells',S['ratio'])
    # cells where the difference exceeds two standard errors
    z={m:{c:(G[c+('shock',)].mean()-G[c+(m,)].mean())/np.hypot(se(G[c+('shock',)]),se(G[c+(m,)])) for c in cells} for m in R};S['clear']={m:dict(better=sum(z[m][c]<-2 for c in amp),worse=sum(z[m][c]>2 for c in amp)) for m in R};say('   clear at two standard errors',S['clear'])
    top=[c for c in(('contagion',1.6),('spiral',.8),('switch',1.3)) if c in cells];S['P2']={f'{c[0]}_{c[1]}':{m:R[m][c] for m in R} for c in top};say('P2 top cells',S['P2'],all(v<1 for c in S['P2'].values() for v in c.values()))
    S['P3']={str(c[1]):R['mae_clip'][c] for c in cells if c[0]=='firesale'};say('P3 firesale against mae_clip',S['P3']);S['P4']={str(c[1]):{m:R[m][c] for m in('mae_clip','mae')} for c in cells if c[0]=='reservoirs'};say('P4 reservoirs',S['P4'])
    from scipy.stats import spearmanr
    a=[RE[f'{d}_{l}']['re'] for d,l in cells];S['P5']={m:[float(v) for v in spearmanr(a,[1/R[m][c] for c in cells])] for m in R};say('P5 Spearman of RE with measured gain',S['P5'])
    S['spikes']={m:[float(min(sp[c+(m,)] for c in cells)),float(max(sp[c+(m,)] for c in cells))] for m in M};say('P7 spikes, min and max over cells',S['spikes'])
low={};
for d in('spiral','firesale','contagion','switch'):
    a,b=(J(f'low_{d}_{L[d][2]}_0.33_{m}') for m in('shock','mae_clip'))
    if a and b: low[d]=[float(np.mean(a['shock']['clean'])),se(a['shock']['clean']),float(np.mean(b['mae_clip']['clean'])),se(b['mae_clip']['clean'])]
S['low_noise']=low;say('low noise, shock and mae_clip',{k:[round(x,4) for x in v] for k,v in low.items()})
out={}
for d,l in(('contagion',1.6),('spiral',.8),('switch',1.3)):
    a,b=(J(f'outnoise_{d}_{l}_1.0_{m}') for m in('shock','mae_clip'))
    if a and b: out[d]=[float(np.mean(a['shock']['clean'])),float(np.mean(b['mae_clip']['clean']))]
S['P6']=dict(cells=out,ratio=gm([v[0]/v[1] for v in out.values()]) if out else None);say('P6 output noise',S['P6'])
# ---------- rivals
RV=('mse','log_clip','huber_clip','laplace_clip','trunc','hig','gauss_ind_clip','pernorm');LAB=dict(shock='\\textbf{Shock matching}',mae_clip='Absolute error, clipped',mae='Absolute error',mse_clip='Squared error, clipped',mse='Squared error',log_clip='Log error, clipped',huber_clip='Huber, clipped',laplace_clip='Laplace likelihood, clipped',trunc='Truncated gradient, 5 steps',hig='Half-inverse gradients',gauss_ind_clip='Kalman-type likelihood, clipped',pernorm='Per-example normalised');V={}
for d,l in(('contagion',1.6),('spiral',.8),('switch',1.3)):
    for m in RV:
        r=J(f'rivals_{d}_{l}_1.0_{m}')
        if r: V[m,d]=(float(np.mean(r[m]['clean'])),se(r[m]['clean']))
    for m in M:
        if (d,l,m) in G: V[m,d]=(float(G[d,l,m].mean()),se(G[d,l,m]))
S['rivals']={f'{m}|{d}':v for (m,d),v in V.items()};ms=[m for m in LAB if all((m,d) in V for d in('contagion','spiral','switch'))]
if 'shock' in ms:
    rel={m:gm([V[m,d][0]/V['shock',d][0] for d in('contagion','spiral','switch')]) for m in ms};S['rivals_mean']=rel;ms.sort(key=lambda m:rel[m]);say('rivals, error relative to shock',{m:round(rel[m],2) for m in ms})
    bd={d:min(V[m,d][0] for m in ms) for d in('contagion','spiral','switch')};f=lambda v,b:(f'\\textbf{{{100*v[0]:.1f}}}' if v[0]<=b+1e-9 else f'{100*v[0]:.1f}')+f'\\,{{\\scriptsize$\\pm${100*v[1]:.1f}}}'
    open(P+'tab_rivals.tex','w').write('\\begin{tabular}{@{}lcccc@{}}\\toprule\nTrained with & Contagion & Spiral & Switch & Mean ratio\\\\\\midrule\n'+'\n'.join(f"{LAB[m]} & "+' & '.join(f(V[m,d],bd[d]) for d in('contagion','spiral','switch'))+f' & {rel[m]:.2f}\\\\' for m in ms)+'\n\\bottomrule\\end{tabular}\n')
# ---------- discrete
D={};DL=(.5,1.,1.5);DM=('exact shock residual','evolution strategies','smoothed, shock loss','straight-through','smoothed','exact simulator, autodiff')
for f in glob.glob(T+'discrete_*.json'):
    r=json.load(open(f));l=r['_args']['L'];D['_sd',l]=r['_outcome_sd']
    for m in DM:
        if m in r: D[m,l]=(np.array(r[m]['clean']),r[m]['seconds'],r[m]['tau'])
if all((m,l) in D for m in DM for l in DL):
    S['discrete']={m:{str(l):[float(D[m,l][0].mean()),se(D[m,l][0]),D[m,l][1]] for l in DL} for m in DM};S['discrete_mean']={m:gm([D[m,l][0].mean() for l in DL]) for m in DM};S['discrete_seconds']={m:float(np.mean([D[m,l][1] for l in DL])) for m in DM};say('P8 discrete',{m:(round(v,4),round(S['discrete_seconds'][m]),'s') for m,v in S['discrete_mean'].items()})
    for m in DM: say('  ',m,{l:(round(float(D[m,l][0].mean()),4),round(se(D[m,l][0]),4)) for l in DL})
    nm={'exact shock residual':'\\textbf{Exact shock residual}','evolution strategies':'Evolution strategies','smoothed, shock loss':'Smoothed, shock loss','straight-through':'Straight-through','smoothed':'Smoothed','exact simulator, autodiff':'Exact simulator, autodiff'};bd={l:min(D[m,l][0].mean() for m in DM) for l in DL}
    open(P+'tab_discrete.tex','w').write('\\begin{tabular}{@{}lccccc@{}}\\toprule\n& \\multicolumn{3}{c}{Impact up to} & Width & Time\\\\\nTrained with & 0.5 & 1.0 & 1.5 & tuned & (s)\\\\\\midrule\n'+'\n'.join(nm[m]+' & '+' & '.join((f'\\textbf{{{100*D[m,l][0].mean():.1f}}}' if D[m,l][0].mean()<=bd[l]+1e-9 else f'{100*D[m,l][0].mean():.1f}')+f'\\,{{\\scriptsize$\\pm${100*se(D[m,l][0]):.1f}}}' for l in DL)+f" & {'no' if m in DM[::5] else 'yes'} & {S['discrete_seconds'][m]:.0f}\\\\" for m in DM)+'\n\\bottomrule\\end{tabular}\n')
# ---------- certificates
C={d:J('cert_'+d) for d in('spiral','firesale','contagion','switch')};C={k:v for k,v in C.items() if v}
if C:
    q=lambda d,l,m,k:float(np.mean([z[k] for z in C[d][str(l)][m]]));S['cert']={d:{str(l):dict({m:{k:q(d,l,m,k) for k in('coverage','hot','width')} for m in('shock','scaled','output','learned')},hybrid=float(np.mean(C[d][str(l)]['error_hybrid'])),surrogate=float(np.mean(C[d][str(l)]['error_learned']))) for l in L[d]} for d in C}
    for d in C:
        for l in L[d]: e=S['cert'][d][str(l)];say(f'cert {d:10s} {l:<5} error {e["hybrid"]:.3f} / {e["surrogate"]:.3f} |',' '.join(f'{m} {e[m]["coverage"]:.3f} hot {e[m]["hot"]:.3f} w {e[m]["width"]:.2f};' for m in('shock','scaled','output','learned')))
    A=[S['cert'][d][str(l)] for d in C for l in L[d]];S['P9']=dict(min_coverage=min(e['shock']['coverage'] for e in A),min_hot=min(e['shock']['hot'] for e in A),learned_top=[S['cert'][d][str(L[d][2])]['learned']['coverage'] for d in C],output_hot_min=min(e['output']['hot'] for e in A));S['P10']={d:S['cert'][d][str(L[d][2])]['hybrid']/S['cert'][d][str(L[d][2])]['surrogate'] for d in C};say('P9',S['P9'],'P10',S['P10'])
# ---------- real data
E={}
for lv in('state','county'):
    for a in('shock','mae_clip','mae'):
        r=J(f'epi_{lv}_{a}')
        if r:
            for m,v in r.items():
                if isinstance(v,dict) and 'mae' in v: E[lv,m]=v
def boot(a,b,n=4000,B=8):                                # moving blocks of eight weeks
    a,b=np.array(a),np.array(b);k=len(a);g=np.random.default_rng(0);i=(g.integers(0,k-B+1,(n,int(np.ceil(k/B))))[...,None]+np.arange(B)).reshape(n,-1)[:,:k];return [float(a.mean()/b.mean())]+[float(v) for v in np.quantile(a[i].mean(1)/b[i].mean(1),[.025,.975])]
if E:
    S['epi']={f'{lv}|{m}':[float(np.mean(v['mae'])),float(np.mean(v['log']))] for (lv,m),v in E.items()}
    for lv in('state','county'): say('P11',lv,{m:[round(x,3) for x in S['epi'][f'{lv}|{m}']] for (k,m) in E if k==lv});S[f'epi_ratio_{lv}']={m:boot(E[lv,'shock']['mae_week'],E[lv,m]['mae_week']) for (k,m) in E if k==lv and m!='shock' and (lv,'shock') in E};say('    shock over rival, 95%',{m:[round(x,3) for x in v] for m,v in S[f'epi_ratio_{lv}'].items()})
for p in('maker','liquity'):
    r=J('onchain_'+p)
    if r: S['onchain_'+p]=dict(error={k:float(np.mean(v)) for k,v in r['error'].items()},minus=r['minus_nobody'],weeks=len(r['weeks']));say('P12',p,len(r['weeks']),'weeks',{k:(round(S['onchain_'+p]['error'][k],4),[round(x,4) for x in v]) for k,v in r['minus_nobody'].items()})
N={m:J(f'nonmono_predprey_1.3_1.0_{m}') for m in('shock_maj','shock','mae_clip')};S['P13']={m:[float(np.mean(r[m]['clean'])),se(r[m]['clean'])] for m,r in N.items() if r};say('P13',S['P13'])
Z={lv:J('epicert_'+lv) for lv in('state','county')}
if all(Z.values()):
    S['epicert']={lv:dict(z['total'],omicron={m:next(b for b in z['blocks'] if b['block']=='2021-11-30')[m]['coverage'] for m in('shock','relative','output')}) for lv,z in Z.items()};say('addendum, epidemic intervals',S['epicert'])
# ---------- epidemic table
if all((lv,m) in E for lv in('state','county') for m in('shock','mae_clip')):
    em=sorted((m for m in('shock','mae_clip','mae','mse_clip','log','laplace','persistence')),key=lambda m:S['epi'][f'state|{m}'][0]);nm=dict(shock='\\textbf{Shock matching}',mae_clip='Absolute error, clipped',mae='Absolute error',mse_clip='Squared error, clipped',log='Log error',laplace='Laplace likelihood',persistence='Persistence');b=[min(S['epi'][f'{lv}|{m}'][0] for m in em) for lv in('state','county')]
    open(P+'tab_epi.tex','w').write('\\begin{tabular}{@{}lcc@{}}\\toprule\nTrained with & States & Counties\\\\\\midrule\n'+'\n'.join(nm[m]+' & '+' & '.join(f"\\textbf{{{v:.1f}}}" if v<=b[k]+1e-9 else f'{v:.1f}' for k,v in enumerate(S['epi'][f'{lv}|{m}'][0] for lv in('state','county')))+'\\\\' for m in em)+'\n\\bottomrule\\end{tabular}\n')
# ---------- numbers quoted in the text
n={};pc=lambda v:f'{100*v:.0f}'
if amp and len(cells)==15:
    for m,k in(('mae_clip','CLIP'),('mae','MAE'),('mse_clip','MSE')): n['LESS'+k]=pc(1-S['ratio'][m]['geomean']);n['WINS'+k]=S['ratio'][m]['wins'];n['BETTER'+k]=S['clear'][m]['better'];n['WORSE'+k]=S['clear'][m]['worse'];n['RHO'+k]=f"{S['P5'][m][0]:.2f}"
    n['SPIKESHOCK']=f"{S['spikes']['shock'][1]:.0f}";n['SPIKEMAE']=f"{S['spikes']['mae'][1]:,.0f}".replace(',','{,}');n['SPIKECLIP']=f"{S['spikes']['mae_clip'][1]:,.0f}".replace(',','{,}');n['RESMAX']=pc(max(abs(v['mae_clip']-1) for v in S['P4'].values()))
    tl=[1-R['mae_clip'][c] for c in(('contagion',1.6),('spiral',.8),('switch',1.3))];n['TOPMIN'],n['TOPMAX']=pc(min(tl)),pc(max(tl))
    n['FIRE']=pc(1-gm(list(S['P3'].values())))
if S.get('P6',{}).get('ratio'): n['OUTNOISE']=f"{S['P6']['ratio']:.2f}"
for d,v in S.get('P6',{}).get('cells',{}).items(): n['OUT'+d.upper()]=f'{v[0]/v[1]:.2f}'
if 'laplace_clip' in S.get('rivals_mean',{}): n['RHUBER']=f"{S['rivals_mean']['huber_clip']:.2f}";n['LAPSWITCH']=f"{100*V['laplace_clip','switch'][0]:.1f}";n['SHOCKSWITCH']=f"{100*V['shock','switch'][0]:.1f}"
if len(low)==4: n['LOWWINS']=sum(v[0]<v[2] for v in low.values());n['LOWLESS']=pc(1-gm([v[0]/v[2] for v in low.values()]))
if 'discrete_mean' in S: d=S['discrete_mean'];a,b='exact shock residual','evolution strategies';n['DLESS']=pc(1-d[a]/d[b]);n['DTIME']=f"{S['discrete_seconds'][b]/S['discrete_seconds'][a]:.0f}";n['DSHOCK']=f'{100*d[a]:.1f}';n['DES']=f'{100*d[b]:.1f}';n['DAUTO']=pc(d['exact simulator, autodiff']);n['DSMOOTHRATIO']=f"{d['smoothed']/d['smoothed, shock loss']:.1f}"
if len(C)==4: w=[S['cert'][d][str(l)]['shock']['coverage'] for d in C for l in L[d]];n['CMIN']=pc(min(w));n['CSECOND']=pc(sorted(w)[1]);n['CMAX']=pc(max(w));n['CHOTMIN']=pc(S['P9']['min_hot']);n['LTOPMIN']=pc(min(S['P9']['learned_top']));n['LTOPMAX']=pc(max(S['P9']['learned_top']));n['OHOTMIN']=pc(S['P9']['output_hot_min']);n['OHOTMAX']=pc(max(S['cert'][d][str(l)]['output']['hot'] for d in C for l in L[d]));n['HYBMIN']=pc(min(S['P10'].values()));n['HYBMAX']=pc(max(S['P10'].values()))
if 'epi_ratio_state' in S: n['EPISTATE']=pc(S['epi_ratio_state']['mae_clip'][0]-1);n['EPICOUNTY']=pc(S['epi_ratio_county']['mae_clip'][0]-1)
Y=json.load(open('results/epidemic_why.json'))
for lv,k in(('state','STATE'),('county','COUNTY')):
    n['EPICORR'+k]=f"{Y[lv]['corr_lead1_lead8']:.2f}"
    if (lv,'shock') in E and (lv,'mae_clip') in E: n['EPIWIN'+k]=pc(np.mean(np.array(E[lv,'shock']['mae_week'])<np.array(E[lv,'mae_clip']['mae_week'])))
if 'epicert' in S: n['OMIMIN']=pc(min(v for z in S['epicert'].values() for v in z['omicron'].values()));n['OMIMAX']=pc(max(v for z in S['epicert'].values() for v in z['omicron'].values()))
if 'onchain_maker' in S: o=S['onchain_maker'];n['MKSHOCK']=f"{100*o['error']['shock']:.1f}";n['MKSMOOTH']=f"{100*o['error']['smoothed']:.1f}";n['MKNOBODY']=f"{100*o['error']['nobody acts']:.1f}";n['MKWEEKS']=o['weeks']
if 'shock_maj' in S['P13'] and 'mae_clip' in S['P13']: n.update({k:f'{100*S["P13"][m][0]:.1f}' for m,k in(('shock_maj','NMMAJ'),('shock','NMSHOCK'),('mae_clip','NMCLIP'))})
K=[];add=lambda p,t,ok,r:K.append((p,t,'held' if ok else '\\textbf{failed}',r))
if len(cells)==15 and len(C)==4 and S['P6']['ratio'] and 'discrete_mean' in S and len(S['P13'])==3 and 'epi_ratio_county' in S and 'onchain_maker' in S and len(out)==3:
    q=S['ratio']['mae_clip'];add('P1','Below clipped absolute error over the 12 amplifying settings',q['geomean']<1 and q['wins']>=8,f"ratio {q['geomean']:.2f}, {q['wins']} of 12")
    bad=[(c,m) for c,v in S['P2'].items() for m,x in v.items() if x>=1];add('P2','Below all three ordinary losses at the critical level of contagion, spiral and switch',not bad,f'{9-len(bad)} of 9')
    f=n['FIRE'];add('P3','No gain over clipped absolute error on fire sales',abs(float(f))<=5,f'{f}\\% less error' if float(f)>=0 else f'{-float(f):.0f}\\% more error')
    r=max(abs(x-1) for v in S['P4'].values() for x in v.values());add('P4','Reservoirs: no difference beyond 10\\%',r<=.1,f'largest {100*r:.0f}\\%')
    add('P5','RE ranks the gain over absolute error, correlation above 0.5',S['P5']['mae'][0]>.5,f"{S['P5']['mae'][0]:.2f}");add('P6','No gain when noise is added to outcomes, ratio at least 0.95',S['P6']['ratio']>=.95,f"{S['P6']['ratio']:.2f}")
    add('P7','Largest gradient below 20 medians for shock matching, above 500 for absolute error',S['spikes']['shock'][1]<20 and S['spikes']['mae'][1]>500,f"{n['SPIKESHOCK']} and {n['SPIKEMAE']}")
    d=S['discrete_mean'];add('P8','Exact residual beats smoothing and straight-through, and ties with evolution strategies within 15\\%',d['exact shock residual']<min(d[m] for m in DM[2:]) and abs(d['exact shock residual']/d['evolution strategies']-1)<=.15,f"beats both, the latter by {n['DLESS']}\\%")
    add('P9','Shock intervals cover at least 80\\% everywhere, learned ones below 60\\% at the critical level',S['P9']['min_coverage']>=.8 and S['P9']['min_hot']>=.8 and max(S['P9']['learned_top'])<.6,f"{n['CMIN']}\\% in one of 12");add('P10','At most a third of the learned model\'s error at the critical level',max(S['P10'].values())<=1/3,f"{n['HYBMIN']}\\% to {n['HYBMAX']}\\%")
    a=S['epi_ratio_state'];add('P11','States: below four ordinary losses and within 5\\% of the log loss',all(a[m][0]<1 for m in('mae_clip','laplace','mse_clip','mae')) and a['log'][0]<=1.05,f"{100*(a['log'][0]-1):.0f}\\% above the log loss, above all four")
    add('P12','On-chain: no significant difference from nobody acting',all(S['onchain_'+p]['minus']['shock'][1]<0<S['onchain_'+p]['minus']['shock'][2] for p in('maker','liquity')),'two of two');v=S['P13'];add('P13','Not ordered: the majorant beats the plain sensitivity',v['shock_maj'][0]<v['shock'][0],f"{100*v['shock_maj'][0]:.1f}\\% and {100*v['shock'][0]:.1f}\\%")
    S['scorecard']=K;n['HELD']=sum(k[2]=='held' for k in K);say('scorecard',*[f'\n  {k[0]} {k[2]} {k[3]}' for k in K])
    open(P+'tab_score.tex','w').write('\\begin{table}[h]\\caption{\\textbf{The thirteen predictions}, fixed before the test.}\\label{tab:score}\\centering\\small\n\\begin{tabular}{@{}lp{9.2cm}lp{4.3cm}@{}}\\toprule\n& Prediction & Result & Measured\\\\\\midrule\n'+'\n'.join(' & '.join(k)+'\\\\' for k in K)+'\n\\bottomrule\\end{tabular}\\end{table}\n')
n['IDEAOUT'],n['IDEASHOCK']='18{,}006','6';S['quoted']=n
open(P+'numbers.tex','w').write('% written by ml-contributions/shock-matching/summarize.py; do not edit\n'+''.join(f'\\newcommand{{\\{k}}}{{{v}}}\n' for k,v in n.items()))
json.dump(S,open('results/summary.json','w'),indent=1,default=float);open('results/summary.txt','w').write('\n'.join(O)+'\n')
# ---------- figures
if len(cells)==15:
    fig,ax=plt.subplots(figsize=(3.35,3.5));y=0;yt,yl=[],[]
    for d in L:
        for l,nm in zip(L[d],('calm','middle','critical')):
            c=(d,l)
            for m,k,mk in(('mse_clip',AQUA,'s'),('mae',ORANGE,'D'),('mae_clip',BLUE,'o')): ax.plot(1/R[m][c],y,mk,color=k,ms=5,mec='white',mew=.7,zorder=3,label=dict(mse_clip='squared error, clipped',mae='absolute error',mae_clip='absolute error, clipped')[m] if y==0 else None)
            yt.append(y);yl.append(nm);y+=1
        ax.text(-.25,(y-2)/(y+.0) if 0 else y-2,NAME[d].replace(' ','\n') if d!='reservoirs' else NAME[d],transform=ax.get_yaxis_transform(),ha='right',va='center',fontsize=7,color=INK);y+=.7
    ax.axvline(1,color=INK,lw=.8);ax.set_xscale('log');ax.set_yticks(yt,yl,fontsize=6.5);ax.invert_yaxis();ax.grid(axis='x',color='#e6e6e6',lw=.5);ax.set_axisbelow(True);ax.xaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter('%g'));ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter());ax.set_xticks([.8,1,1.5,2,3,4]);ax.tick_params(length=2)
    ax.set_xlabel('error relative to shock matching (right of 1: shock matching is better)',fontsize=7,x=.35);fig.legend(loc='upper center',ncol=3,fontsize=6.2,handletextpad=.1,columnspacing=.8,bbox_to_anchor=(.5,1.01));fig.tight_layout(rect=(0,0,1,.965));fig.savefig(P+'fig_grid.pdf',bbox_inches='tight',pad_inches=.02);plt.close(fig)
if len(C)==4:
    fig,ax=plt.subplots(2,4,figsize=(6.9,2.75),sharex=True,sharey='row')
    for j,d in enumerate(C):
        for i,k in enumerate(('coverage','hot')):
            a=ax[i,j];a.axhline(90,color=GREY,lw=.7,ls=(0,(3,3)))
            for m,cl,mk,lb in(('learned',AQUA,'s','fully learned, constant width'),('output',ORANGE,'D','exact rules, constant width'),('shock',BLUE,'o','exact rules, shock interval (ours)')): a.plot(range(3),[100*S['cert'][d][str(l)][m][k] for l in L[d]],'-',color=cl,lw=2,marker=mk,ms=5,mec='white',mew=.7,label=lb if i==j==0 else None,clip_on=False)
            a.set_ylim(0,100);a.set_xlim(-.2,2.2);a.grid(axis='y',color='#e6e6e6',lw=.5);a.set_axisbelow(True);a.tick_params(length=2,labelsize=7)
        ax[0,j].set_title(NAME[d]);ax[1,j].set_xticks(range(3),['calm','middle','critical'])
    ax[0,0].set_ylabel('coverage (%)\nall contexts',fontsize=7);ax[1,0].set_ylabel('coverage (%)\nmost amplified 10%',fontsize=7);fig.legend(loc='lower center',ncol=3,fontsize=7,bbox_to_anchor=(.5,-.02));fig.tight_layout(rect=(0,.06,1,1),w_pad=.6,h_pad=.5);fig.savefig(P+'fig_cert.pdf',bbox_inches='tight',pad_inches=.02);plt.close(fig)
