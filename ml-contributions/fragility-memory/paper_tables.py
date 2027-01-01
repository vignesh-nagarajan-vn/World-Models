"""Every number, table and figure of paper/fragility-memory.   paper_tables.py SUMMARY.json CHAIN_SCORE.json CALM_RANGE.json LEAK_FREE_DEV_SUMMARY.json
SUMMARY is written by summarize.py and CHAIN_SCORE by chain_score.py, both on the test runs."""
import sys,json,os
P=os.path.join(os.path.dirname(os.path.abspath(__file__)),'../../paper/fragility-memory/');S,CS,CR=(json.load(open(a)) for a in sys.argv[1:4])
NM={'fragility':'Fragility memory','gru':'GRU','ssm':'State-space model','transformer':'Transformer','fpa':'First Passage Attention','preisach':'Preisach relays','nomem':'No memory','gbm':'Boosted trees','loglinear':'Log-linear','mean':'Average training map$^\\dagger$'}
AB={'fragility':'Full layer','fragility-fresh':'Crowd redrawn every step','fragility-noassim':'No correction','fragility-noadapt':'No rate update','fragility-noassim-noadapt':'Neither','fragility-norush':'No speed law','fragility-heatmap':'Industry heatmap','fragility-eraseall':'Crossed agents all leave','fragility-noerase':'Failed agents stay','fragility-flat':'One leaving rate'}
def num(v,best=False,lo=-9.99): s=f'{v:.2f}' if v>lo else f'$<{lo:.0f}$';s=s.replace('-','$-$') if s[0]=='-' else s;return f'\\textbf{{{s}}}' if best else s
tab=lambda cols,head,rows:'\\begin{tabular}{@{}'+cols+'@{}}\\toprule\n'+head+'\\\\\\midrule\n'+'\n'.join(rows)+'\n\\bottomrule\\end{tabular}\n'
col=[('perp','long>0.02'),('perp','long>0.04'),('perp','long>0.07'),('perp','short>0.04'),('unseen','long>0.02'),('unseen','long>0.04'),('unseen','long>0.07')]
def val(c,m,mo): a,b=c;e=S.get(a,{}).get(b,{}).get('events',{}).get(f'{m}|{mo}');return None if e is None else e['d2']
def block(mo,ms):
    R=[]
    for m in ms:
        v=[val(c,m,mo) for c in col]
        if all(x is None for x in v): continue
        R.append(NM[m]+' & '+' & '.join('--' if x is None else num(x,x>=best[i]-5e-5) for i,x in enumerate(v))+'\\\\')
    return R
allm=list(NM)[:-1];best=[max([x for m in allm for mo in('calm','all') if (x:=val(c,m,mo)) is not None] or [9]) for c in col]
open(P+'tab_perp.tex','w').write(tab('lccccccc','& \\multicolumn{4}{c}{Contracts seen in training} & \\multicolumn{3}{c}{Contracts never seen}\\\\\\cmidrule(r){2-5}\\cmidrule(l){6-8}\n& fall $>$2\\% & $>$4\\% & $>$7\\% & rise $>$4\\% & fall $>$2\\% & $>$4\\% & $>$7\\%',['\\multicolumn{8}{@{}l}{\\emph{Trained on calm hours only}}\\\\']+block('calm',allm)+['\\midrule\\multicolumn{8}{@{}l}{\\emph{Trained on all hours, crashes included}}\\\\']+block('all',allm)))
R=[]
for m,n in AB.items():
    v=[val(c,m,'calm') for c in(col[1],col[2],col[3],col[5])]
    if v[0] is not None: R.append(n+' & '+' & '.join('--' if x is None else num(x) for x in v)+'\\\\')
open(P+'tab_abl.tex','w').write(tab('lcccc','& \\multicolumn{3}{c}{Seen} & Never seen\\\\\\cmidrule(r){2-4}\\cmidrule(l){5-5}\n& fall $>$4\\% & $>$7\\% & rise $>$4\\% & fall $>$4\\%',R))
DR=['0.05','0.10','0.20','0.30','0.40'];ch=[('fragility','all'),('fragility','calm'),('gbm','all'),('gru','all'),('ssm','all'),('loglinear','all'),('mean','all')]
e=lambda d,m,mo:CS[d]['models'].get(f'{m}|{mo}');b={d:min(e(d,m,mo)['err'] for m,mo in ch if m!='mean' and e(d,m,mo)) for d in DR};w=lambda m,mo:S['chain'][f'{m}|{mo}']['0.20']['within'];bw=max(w(m,mo) for m,mo in ch if m!='mean')
R=[NM[m]+(', calm' if mo=='calm' else '')+' & '+' & '.join(num(e(d,m,mo)['err'],m!='mean' and e(d,m,mo)['err']<=b[d]+5e-5) for d in DR)+' & '+(num(w(m,mo),w(m,mo)>=bw-5e-5) if m!='mean' else '--')+'\\\\' for m,mo in ch if e('0.20',m,mo)]
open(P+'tab_chain.tex','w').write(tab('lcccccc','& \\multicolumn{5}{c}{Error in dollars at risk, price fall of} & Timing\\\\\\cmidrule(r){2-6}\n& 5\\% & 10\\% & 20\\% & 30\\% & 40\\% & 20\\%',R))
# further results: intervals of the gap, ablations on chain
best4=lambda a,k:max(((m,mo) for m in allm if m!='fragility' for mo in('calm','all') if val((a,k),m,mo) is not None),key=lambda q:val((a,k),*q))
R=[]
for a,nm in(('perp','seen'),('unseen','never seen')):
    for k,t in(('long>0.02','fall $>$2\\%'),('long>0.04','fall $>$4\\%'),('long>0.07','fall $>$7\\%'),('short>0.02','rise $>$2\\%'),('short>0.04','rise $>$4\\%'),('short>0.07','rise $>$7\\%')):
        if k not in S.get(a,{}): continue
        q=S[a][k];o=q['events']['fragility|calm'];m=best4(a,k);r=q['events']['|'.join(m)];R.append(f"{nm}, {t} & {q['hours']} & {q['days']} & {100*q['top3_day_share']:.0f}\\% & {num(o['d2'])} [{o['lo']:.2f}, {o['hi']:.2f}] & {NM[m[0]]}, {m[1]} & {num(r['d2'])} & {r['behind_ours']:.2f} [{r['behind_lo']:.2f}, {r['behind_hi']:.2f}]\\\\")
T1=tab('lccccccc','Contracts, event & Hours & Days & Top 3 days & Ours, calm & Best rival & Score & Gap',R)
R=[]
for m,n in(('fragility','Full layer'),('fragility-fresh','Crowd redrawn every day'),('fragility-noassim','No correction'),('fragility-noerase','Failed agents stay'),('fragility-flat','One leaving rate')):
    if e('0.20',m,'all'): R.append(n+' & '+' & '.join(num(e(d,m,'all')['err']) for d in DR)+' & '+num(w(m,'all'))+'\\\\')
T2=tab('lcccccc','& 5\\% & 10\\% & 20\\% & 30\\% & 40\\% & Timing, 20\\%',R)
open(P+'tab_more.tex','w').write('\\begin{table}[h]\\centering\\small\n'+T1+'\\caption{Every event size on the exchange test: share of deviance explained, with 95\\% intervals from resampling days. \\emph{Top 3 days}: share of all liquidations in these hours that fell on the three largest days. \\emph{Gap}: ours trained on calm hours minus the best rival in either mode.}\\label{tab:events}\\end{table}\n\\begin{table}[h]\\centering\\small\n'+T2+'\\caption{Ablations on-chain: error in dollars at risk by price fall, and the rank correlation within a market.}\\label{tab:chainabl}\\end{table}\n')
J=json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)),'protocol.json')));g=lambda a,k,m,mo:val((a,k),m,mo);ev=lambda a,k,m,mo:S[a][k]['events'][f'{m}|{mo}']
pr={}
m=best4('unseen','long>0.04');x=ev('unseen','long>0.04',*m);pr['P1']=(g('unseen','long>0.04','fragility','calm')>x['d2'] and x['behind_lo']>0,f"{num(g('unseen','long>0.04','fragility','calm'))} against {num(x['d2'])} ({NM[m[0]]}, {m[1]}), gap {x['behind_ours']:.2f} [{x['behind_lo']:.2f}, {x['behind_hi']:.2f}]")
for p,k in(('P2','long>0.04'),('P4','short>0.04')): m=best4('perp',k);x=ev('perp',k,*m);pr[p]=(g('perp',k,'fragility','calm')>x['d2'],f"{num(g('perp',k,'fragility','calm'))} against {num(x['d2'])} ({NM[m[0]]}, {m[1]}), gap {x['behind_ours']:.2f} [{x['behind_lo']:.2f}, {x['behind_hi']:.2f}]")
a,b2=g('perp','long>0.04','fragility','calm'),g('perp','long>0.04','fragility','all');pr['P3']=(a>=b2-.03,f'{num(a)} and {num(b2)}')
a,b2=g('perp','long>0.07','gbm','calm'),g('perp','long>0.07','loglinear','calm');pr['P5']=(max(a,b2)<0,f'trees {num(a)}, log-linear {num(b2)}')
av=lambda m:(g('perp','long>0.04',m,'calm')+g('perp','short>0.04',m,'calm'))/2;q={m:av(m) for m in('fragility','fragility-fresh','fragility-noassim','fragility-noadapt')};pr['P6']=(all(q[m]<q['fragility'] for m in q if m!='fragility'),'full {}, fresh {}, noassim {}, noadapt {}'.format(*(num(v) for v in q.values())))
a=g('perp','long>0.04','fragility-heatmap','calm');pr['P7']=(a<=g('perp','long>0.04','fragility','calm')-.1,f"{num(a)} against {num(g('perp','long>0.04','fragility','calm'))}")
rv=[('gbm','all'),('gru','all'),('ssm','all'),('loglinear','all')];pr['P8']=(all(e(d,*m)['lo']>0 for d in('0.20','0.30') for m in rv),'; '.join(f"{int(float(d)*100)}\\%: ours {num(e(d,'fragility','all')['err'])}, best rival {num(min(e(d,*m)['err'] for m in rv))}, smallest lower end of a gap {num(min(e(d,*m)['lo'] for m in rv))}" for d in('0.20','0.30')))
wi=lambda d,m,mo:S['chain'][f'{m}|{mo}'][d]['within'];pr['P9']=(all(wi(d,'fragility','all')>max(wi(d,*m) for m in rv) for d in('0.10','0.15','0.20','0.30')),', '.join(f"{int(round(float(d)*100))}\\%: {num(wi(d,'fragility','all'))} against {num(max(wi(d,*m) for m in rv))}" for d in('0.10','0.15','0.20','0.30')))
pr['P10']=(all(e(d,'gbm','all')['lo']<=0 for d in('0.05','0.10')),', '.join(f"{int(float(d)*100)}\\%: ours {num(e(d,'fragility','all')['err'])}, trees {num(e(d,'gbm','all')['err'])}" for d in('0.05','0.10')))
pr['P11']=(all(e(d,'fragility','calm')['err']<=e(d,'fragility','all')['err']+.05 for d in('0.20','0.30')),', '.join(f"{int(float(d)*100)}\\%: {num(e(d,'fragility','calm')['err'])} and {num(e(d,'fragility','all')['err'])}" for d in('0.20','0.30')))
esc=lambda s:s.replace('%','\\%')
open(P+'tab_predictions.tex','w').write('\\begin{center}\\small\\begin{tabular}{@{}lp{.47\\linewidth}lp{.38\\linewidth}@{}}\\toprule\n& Prediction & Held & Outcome\\\\\\midrule\n'+'\n'.join(f"{k} & {esc(J['predictions'][k])} & {'yes' if pr[k][0] else 'no'} & {pr[k][1]}\\\\" for k in J['predictions'])+'\n\\bottomrule\\end{tabular}\\end{center}\n')
N={'nparamlayer':'96','nfeat':'67','npred':len(pr),'nheld':sum(v[0] for v in pr.values()),'covspeed':f"{100*CR['>0.04']['speed seen in calm']['volume']:.0f}\\%"}
for a,t in(('perp','seen'),('unseen','new')):
    for k,u in(('long>0.02','two'),('long>0.04','four'),('long>0.07','seven'),('short>0.04','up')):
        if k in S.get(a,{}):
            m=best4(a,k);x=ev(a,k,*m);N[t+u]=num(g(a,k,'fragility','calm'));N[t+u+'riv']=num(x['d2']);N[t+u+'rivname']=f"{NM[m[0]]}";N[t+u+'gap']=f"{x['behind_ours']:.2f} [{x['behind_lo']:.2f}, {x['behind_hi']:.2f}]".replace('-','$-$');N[t+u+'hours']=S[a][k]['hours'];N[t+u+'days']=S[a][k]['days'];N[t+u+'top']=f"{100*S[a][k]['top3_day_share']:.0f}\\%"
for d,u in(('0.05','five'),('0.10','ten'),('0.20','twenty'),('0.30','thirty'),('0.40','forty')): N['ch'+u]=num(e(d,'fragility','all')['err']);N['ch'+u+'riv']=num(min(e(d,*m)['err'] for m in rv));N['ch'+u+'tot']=num(e(d,'fragility','all')['total']);N['ch'+u+'usd']=f"{CS[d]['true_usd']/1e6:.0f}"
open(P+'numbers.tex','w').write('% written by ml-contributions/fragility-memory/paper_tables.py\n'+'\n'.join(f'\\newcommand{{\\{k}}}{{{v}}}' for k,v in N.items())+'\n')
for k,v in pr.items(): print(k,'HELD' if v[0] else 'FAILED',v[1])
