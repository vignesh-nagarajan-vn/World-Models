"""Every number and table of paper/fragility-memory.   paper_tables.py FROZEN.json CORRECTED.json SECOND.json CHAIN_SCORE.json CALM_RANGE.json AFTER.json
FROZEN: summarize.py on the first test, as the protocol says. CORRECTED: rescore.py, without the hour after each hole in the archive.
SECOND: hole_score.py on the second test. CHAIN_SCORE: chain_score.py. AFTER: after_checks.py. Prints every prediction with its outcome.
"Within x" is read literally, in both directions. P1 after the correction uses the intervals with 20,000 resamples, because 4,000 leave its lower end at zero."""
import sys,json,os
P=os.path.join(os.path.dirname(os.path.abspath(__file__)),'../../paper/fragility-memory/');FR,S,H2,CS,CR,AF=(json.load(open(a)) for a in sys.argv[1:7]);S1=S;HERE=os.path.dirname(os.path.abspath(__file__))
NM={'fragility':'Fragility memory','gru':'GRU','ssm':'State-space model','transformer':'Transformer','fpa':'First Passage Attention','preisach':'Preisach relays','nomem':'No memory','gbm':'Boosted trees','loglinear':'Log-linear','mean':'Average training map$^\\dagger$'}
AB={'fragility':'Full layer','fragility-fresh':'Crowd redrawn every step','fragility-noassim':'No correction','fragility-noadapt':'No rate update','fragility-noassim-noadapt':'Neither','fragility-norush':'No speed law','fragility-heatmap':'Industry heatmap','fragility-eraseall':'Crossed agents all leave','fragility-noerase':'Failed agents stay','fragility-flat':'One leaving rate'}
def num(v,best=False,lo=-9.99): s=f'{v:.2f}' if v>lo else f'$<{lo:.0f}$';s=s.replace('-','$-$') if s[0]=='-' else s;return f'\\textbf{{{s}}}' if best else s
tab=lambda cols,head,rows:'\\begin{tabular}{@{}'+cols+'@{}}\\toprule\n'+head+'\\\\\\midrule\n'+'\n'.join(rows)+'\n\\bottomrule\\end{tabular}\n'
ev4=[('perp','long>0.04'),('perp','long>0.07'),('perp','short>0.04'),('unseen','long>0.04')];col=[(1,)+c for c in ev4]+[(2,)+c for c in ev4]
def val(c,m,mo):
    a,b=c[-2:];J=S if len(c)==2 else {0:FR,1:S1,2:H2}[c[0]];e=J.get(a,{}).get(b,{}).get('events',{}).get(f'{m}|{mo}');return None if e is None else e['d2']
def block(mo,ms):
    R=[]
    for m in ms:
        v=[val(c,m,mo) for c in col]
        if all(x is None for x in v): continue
        R.append(NM[m]+' & '+' & '.join('--' if x is None else num(x,x>=best[i]-5e-5) for i,x in enumerate(v))+'\\\\')
    return R
allm=list(NM)[:-1];best=[max([x for m in allm for mo in('calm','all') if (x:=val(c,m,mo)) is not None] or [9]) for c in col]
HD='& \\multicolumn{3}{c}{Contracts seen} & New & \\multicolumn{3}{c}{Contracts seen} & New\\\\\\cmidrule(r){2-4}\\cmidrule(r){5-5}\\cmidrule(r){6-8}\\cmidrule(l){9-9}\n& fall $>$4\\% & $>$7\\% & rise $>$4\\% & fall $>$4\\% & fall $>$4\\% & $>$7\\% & rise $>$4\\% & fall $>$4\\%'
def big(name,c): 
    global col,best;k=(col,best);col=c;best=[max([x for m in allm for mo in('calm','all') if (x:=val(q,m,mo)) is not None] or [9]) for q in col];n=len(col);h=HD if n==8 else HD.split(' & \\multicolumn{3}{c}{Contracts seen} & New\\\\')[0]+'\\\\\\cmidrule(r){2-4}\\cmidrule(l){5-5}\n& fall $>$4\\% & $>$7\\% & rise $>$4\\% & fall $>$4\\%'
    top='& \\multicolumn{4}{c}{\\textbf{Test 1:} June to October 2024} & \\multicolumn{4}{c}{\\textbf{Test 2:} March to June 2024}\\\\\n' if n==8 else ''
    open(P+name,'w').write(tab('l'+'c'*n,top+h,[f'\\multicolumn{{{n+1}}}{{@{{}}l}}{{\\emph{{Trained on calm hours only}}}}\\\\']+block('calm',allm)+[f'\\midrule\\multicolumn{{{n+1}}}{{@{{}}l}}{{\\emph{{Trained on all hours, crashes included}}}}\\\\']+block('all',allm)));col,best=k
best=None;big('tab_perp.tex',col);big('tab_frozen.tex',[(0,)+c for c in ev4])
R=[]
for m,n in AB.items():
    v=[val(c,m,'calm') for c in col[:4]+col[4:6]+col[7:8]]
    if v[0] is not None: R.append(n+' & '+' & '.join('--' if x is None else num(x) for x in v)+'\\\\')
open(P+'tab_abl.tex','w').write(tab('lccccccc','& \\multicolumn{4}{c}{Test 1} & \\multicolumn{3}{c}{Test 2}\\\\\\cmidrule(r){2-5}\\cmidrule(l){6-8}\n& fall $>$4\\% & $>$7\\% & rise $>$4\\% & new, fall $>$4\\% & fall $>$4\\% & $>$7\\% & new, fall $>$4\\%',R))
DR=['0.05','0.10','0.20','0.30','0.40'];ch=[('fragility','all'),('fragility','calm'),('gbm','all'),('gru','all'),('ssm','all'),('loglinear','all'),('gbm','calm'),('gru','calm'),('ssm','calm'),('loglinear','calm'),('mean','all')]
e=lambda d,m,mo:CS[d]['models'].get(f'{m}|{mo}');b={d:min(e(d,m,mo)['err'] for m,mo in ch if m!='mean' and e(d,m,mo)) for d in DR};w=lambda m,mo:S['chain'][f'{m}|{mo}']['0.20']['within'];bw=max(w(m,mo) for m,mo in ch if m!='mean')
R=[NM[m]+(', calm' if mo=='calm' else '')+' & '+' & '.join(num(e(d,m,mo)['err'],m!='mean' and e(d,m,mo)['err']<=b[d]+5e-5) for d in DR)+' & '+(num(w(m,mo),w(m,mo)>=bw-5e-5) if m!='mean' else '--')+'\\\\' for m,mo in ch if e('0.20',m,mo)]
open(P+'tab_chain.tex','w').write(tab('lcccccc','& \\multicolumn{5}{c}{Error, for a price fall of} & Timing\\\\\\cmidrule(r){2-6}\n& 5\\% & 10\\% & 20\\% & 30\\% & 40\\% & 20\\%',R))
# further results: every event size with intervals, both tests; ablations on-chain
TT={1:S1,2:H2,0:FR};PC='\\%'
def riv(j,a,k):
    """Best rival in either mode: (model, mode), its entry."""
    E=TT[j][a][k]['events'];m=max((q for q in E if not q.startswith('fragility')),key=lambda q:E[q]['d2']);return m.split('|'),E[m]
ours=lambda j,a,k,mo='calm',m='fragility':TT[j][a][k]['events'][f'{m}|{mo}']['d2']
iv=lambda e:f"{e['behind_ours']:.2f} [{e['behind_lo']:.2f}, {e['behind_hi']:.2f}]".replace('-','$-$')
EV=(('long>0.02','fall $>$2\\%'),('long>0.04','fall $>$4\\%'),('long>0.07','fall $>$7\\%'),('short>0.02','rise $>$2\\%'),('short>0.04','rise $>$4\\%'),('short>0.07','rise $>$7\\%'))
R=[]
for j in(1,2):
    if j==2: R.append('\\midrule')
    for a,nm in(('perp','seen'),('unseen','new')):
        for k,ti in EV:
            q=TT[j][a][k]
            if q['days']<10: continue
            o=q['events']['fragility|calm'];m,r=riv(j,a,k);R.append(f"{j} & {nm}, {ti} & {q['hours']:,} & {q['days']} & {100*q['top3_day_share']:.0f}{PC} & {num(o['d2'])} [{o['lo']:.2f}, {o['hi']:.2f}] & {NM[m[0]]}, {m[1]} & {num(r['d2'])} & {iv(r)}\\\\".replace('[-','[$-$'))
X1=tab('llccccccc','Test & Contracts, event & Hours & Days & Top 3 days & Ours, calm & Best rival & Score & Gap',R)
R=[]
for m,n in(('fragility','Full layer'),('fragility-fresh','Crowd redrawn every day'),('fragility-noassim','No correction'),('fragility-noerase','Failed agents stay'),('fragility-flat','One leaving rate')):
    if e('0.20',m,'all'): R.append(n+' & '+' & '.join(num(e(d,m,'all')['err']) for d in DR)+' & '+num(w(m,'all'))+'\\\\')
X2=tab('lcccccc','& 5\\% & 10\\% & 20\\% & 30\\% & 40\\% & Timing, 20\\%',R)
open(P+'tab_more.tex','w').write('\\begin{table}[h]\\centering\\small\n'+X1+'\\caption{Every event size with at least ten days: share of deviance explained, with 95\\% intervals from resampling days. \\emph{Top 3 days}: share of all liquidations in these hours that fell on the three largest days. \\emph{Gap}: ours trained on calm hours minus the best rival in either mode.}\\label{tab:events}\\end{table}\n\\begin{table}[h]\\centering\\small\n\\input{tab_frozen}\\caption{The first test exactly as frozen, with the wrong hour after the hole in the archive included. Compare Table~\\ref{tab:perp}, left.}\\label{tab:frozen}\\end{table}\n\\begin{table}[h]\\centering\\small\n'+X2+'\\caption{Ablations on-chain: error in dollars at risk by price fall, and the rank correlation within a market.}\\label{tab:chainabl}\\end{table}\n')
if AF.get('seeds'):
    R=[];sc=[('first seen','long>0.04'),('first seen','long>0.07'),('first new','long>0.04'),('second seen','long>0.04'),('second seen','long>0.07'),('second new','long>0.04')]
    for m in('fragility|calm','fpa|all','transformer|all','fpa|calm','transformer|calm'):
        v=[AF['seeds'][a][k][m] for a,k in sc];R.append(f"{NM[m.split('|')[0]]}, {m.split('|')[1]} & "+' & '.join(f"{num(x['d2'])} ({num(min(x['seeds']))} to {num(max(x['seeds']))})" for x in v)+'\\\\')
    open(P+'tab_seeds.tex','w').write(tab('lcccccc','& \\multicolumn{3}{c}{Test 1} & \\multicolumn{3}{c}{Test 2}\\\\\\cmidrule(r){2-4}\\cmidrule(l){5-7}\n& fall $>$4\\% & $>$7\\% & new, $>$4\\% & fall $>$4\\% & $>$7\\% & new, $>$4\\%',R))
# predictions, judged on the frozen scores and on the corrected ones
def judge(j):
    p={};L4,S4,L7='long>0.04','short>0.04','long>0.07'
    for n,a,k,ci in(('P1','unseen',L4,1),('P2','perp',L4,0),('P4','perp',S4,0)):
        m,r=riv(j,a,k);o=ours(j,a,k);p[n]=(o>r['d2'] and(r['behind_lo']>0 or not ci),f"{num(o)} against {num(r['d2'])} ({NM[m[0]]}, {m[1]}), gap {iv(r)}")
    a,b=ours(j,'perp',L4),ours(j,'perp',L4,'all');p['P3']=(abs(a-b)<=.03,f'{num(a)} and {num(b)}')
    a,b=ours(j,'perp',L7,'calm','gbm'),ours(j,'perp',L7,'calm','loglinear');p['P5']=(max(a,b)<0,f'trees {num(a)}, log-linear {num(b)}')
    q=[(ours(j,'perp',L4,'calm',m)+ours(j,'perp',S4,'calm',m))/2 for m in('fragility','fragility-fresh','fragility-noassim','fragility-noadapt')];p['P6']=(max(q[1:])<q[0],'full {}, fresh {}, noassim {}, noadapt {}'.format(*map(num,q)))
    a,b=ours(j,'perp',L4,'calm','fragility-heatmap'),ours(j,'perp',L4);p['P7']=(a<=b-.1,f'{num(a)} against {num(b)}');return p
rv=[('gbm','all'),('gru','all'),('ssm','all'),('loglinear','all')];wi=lambda d,m,mo:S1['chain'][f'{m}|{mo}'][d]['within'];pc=lambda d:f'{round(float(d)*100)}\\%';C={}
C['P8']=(all(e(d,*m)['lo']>0 for d in('0.20','0.30') for m in rv),'; '.join(f"{pc(d)}: ours {num(e(d,'fragility','all')['err'])}, best rival {num(min(e(d,*m)['err'] for m in rv))}" for d in('0.20','0.30')))
C['P9']=(all(wi(d,'fragility','all')>max(wi(d,*m) for m in rv) for d in('0.10','0.15','0.20','0.30')),', '.join(f"{pc(d)}: {num(wi(d,'fragility','all'))} against {num(max(wi(d,*m) for m in rv))}" for d in('0.10','0.15','0.20','0.30')))
C['P10']=(all(e(d,'gbm','all')['lo']<=0 for d in('0.05','0.10')),', '.join(f"{pc(d)}: ours {num(e(d,'fragility','all')['err'])}, trees {num(e(d,'gbm','all')['err'])}" for d in('0.05','0.10')))
C['P11']=(all(abs(e(d,'fragility','calm')['err']-e(d,'fragility','all')['err'])<=.05 for d in('0.20','0.30')),', '.join(f"{pc(d)}: {num(e(d,'fragility','calm')['err'])} and {num(e(d,'fragility','all')['err'])}" for d in('0.20','0.30')))
H={};sq=[m for m in allm if m not in('fragility','gbm','loglinear')]
for n,a in(('H1','perp'),('H2','unseen')):
    E=H2[a]['long>0.04']['events'];m=max((f'{m}|{mo}' for m in sq for mo in('calm','all') if f'{m}|{mo}' in E),key=lambda q:E[q]['d2']);r=E[m];o=ours(2,a,'long>0.04');H[n]=(o>r['d2'] and r['behind_lo']>0,f"{num(o)} against {num(r['d2'])} ({NM[m.split('|')[0]]}, {m.split('|')[1]}), gap {iv(r)}")
a,b=ours(2,'perp','long>0.04'),ours(2,'perp','long>0.04','all');H['H3']=(a>=b-.03,f'{num(a)} and {num(b)}')
q=max(ours(2,'perp','long>0.04','calm',m) for m in sq if f'{m}|calm' in H2['perp']['long>0.04']['events']);H['H4']=(q<=a-.2,f'best {num(q)} against {num(a)}')
J=json.load(open(HERE+'/protocol.json'))['predictions'];JH=json.load(open(HERE+'/protocol_hole.json'))['predictions'];F0,F1=judge(0),judge(1);F1['P1']=(F1['P1'][0] and all(q[1]>0 for q in AF['interval']),F1['P1'][1]+f"; lower end {min(q[1] for q in AF['interval']):.4f} to {max(q[1] for q in AF['interval']):.4f} with 20,000 resamples".replace('-','$-$'));yn=lambda b:'yes' if b else 'no';esc=lambda s:s.replace('%','\\%');R=[]
for k in J: R.append(f"{k} & {esc(J[k])} & "+(f'{yn(F0[k][0])} & {yn(F1[k][0])} & {F1[k][1]}' if k in F1 else f'\\multicolumn{{2}}{{c}}{{{yn(C[k][0])}}} & {C[k][1]}')+'\\\\')
R.append('\\midrule');R+=[f"{k} & {esc(JH[k])} & \\multicolumn{{2}}{{c}}{{{yn(H[k][0])}}} & {H[k][1]}\\\\" for k in JH]
open(P+'tab_predictions.tex','w').write('\\small\\begin{tabular}{@{}lp{.44\\linewidth}ccp{.34\\linewidth}@{}}\\toprule\n& Prediction & Frozen & Corrected & Outcome (corrected)\\\\\\midrule\n'+'\n'.join(R)+'\n\\bottomrule\\end{tabular}\n')
al={**F0,**C};N={'nparamlayer':'96','nfeat':'67','npred':len(J),'nheldfrozen':sum(v[0] for v in al.values()),'nheldcorrected':sum(v[0] for v in {**F1,**C}.values()),'nheldsecond':sum(v[0] for v in H.values()),'failshare':f"{100*AF['share']['>0.04']:.0f}\\%",'covdepth':f"{100*CR['>0.04']['depth seen in calm']['volume']:.0f}\\%",'covspeed':f"{100*CR['>0.04']['speed seen in calm']['volume']:.0f}\\%"}
for j,tn in((0,'frozen'),(1,'first'),(2,'second')):
    for a,an in(('perp','seen'),('unseen','new')):
        for k,u in(('long>0.02','two'),('long>0.04','four'),('long>0.07','seven'),('short>0.04','up')):
            m,r=riv(j,a,k);z=tn+an+u;N[z]=num(ours(j,a,k));N[z+'riv']=num(r['d2']);N[z+'rivname']=f'{NM[m[0]]}';N[z+'rivmode']=m[1];N[z+'gap']=iv(r);N[z+'hours']=f"{TT[j][a][k]['hours']:,}";N[z+'days']=TT[j][a][k]['days'];N[z+'top']=f"{100*TT[j][a][k]['top3_day_share']:.0f}\\%";N[z+'tot']=f"{TT[j][a][k]['events']['fragility|calm']['ratio']:.2f}"
N['nrivals']={6:'six',7:'seven',8:'eight'}.get(len({q.split('|')[0] for q in S1['perp']['long>0.04']['events'] if not q.startswith('fragility')}),'several')
for j,tn in((1,'first'),(2,'second')): N[tn+'calmriv']=num(max(v['d2'] for q,v in TT[j]['perp']['long>0.04']['events'].items() if q.endswith('|calm') and not q.startswith('fragility')))
x=lambda j,m,q:TT[j]['perp']['long>0.04']['events'][f'{m}|calm'][q];N['fpagapone']=num(ours(1,'perp','long>0.04')-ours(1,'perp','long>0.04','calm','fpa'));N['fpagaptwo']=num(ours(2,'perp','long>0.04')-ours(2,'perp','long>0.04','calm','fpa'));N['listriv']=num(AF['listing']['rise>0.02']['d2']);N['listours']=num(AF['listing']['rise>0.02']['ours']);N['calmrivgap']=num(ours(2,'perp','long>0.04')-max(v['d2'] for q,v in H2['perp']['long>0.04']['events'].items() if q.endswith('|calm') and not q.startswith('fragility')))
for j,tn in((1,'one'),(2,'two')): N['ablfresh'+tn]=num(x(j,'fragility','d2')-x(j,'fragility-fresh','d2'));N['ablrush'+tn]=f"{100*x(j,'fragility-norush','ratio'):.0f}\\%";N['off'+tn]=num(AF['offsets'][{1:'first',2:'second'}[j]]['long>0.04']['fragility-nooffset|calm']['d2'])
for d,u in(('0.05','five'),('0.10','ten'),('0.20','twenty'),('0.30','thirty'),('0.40','forty')): N['ch'+u]=num(e(d,'fragility','all')['err']);N['ch'+u+'riv']=num(min(v['err'] for q,v in CS[d]['models'].items() if not q.startswith(('fragility','mean'))));N['ch'+u+'share']=f"{100*CS[d]['share']:.1f}\\%";N['ch'+u+'tot']=num(e(d,'fragility','all')['total']);N['ch'+u+'usd']=f"{CS[d]['true_usd']/1e6:.0f}";N['ch'+u+'win']=num(wi(d,'fragility','all'));N['ch'+u+'rank']=num(e(d,'fragility','all')['corr'])
open(P+'numbers.tex','w').write('% written by ml-contributions/fragility-memory/paper_tables.py\n'+'\n'.join(f'\\newcommand{{\\{k}}}{{{v}}}' for k,v in N.items())+'\n')
for k in J: print(k,*( ('frozen','HELD' if F0[k][0] else 'FAILED',F0[k][1],'| corrected','HELD' if F1[k][0] else 'FAILED',F1[k][1]) if k in F1 else ('HELD' if C[k][0] else 'FAILED',C[k][1])))
for k,v in H.items(): print(k,'HELD' if v[0] else 'FAILED',v[1])
