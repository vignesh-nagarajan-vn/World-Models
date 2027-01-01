"""Tables and numbers of the draft from the scores of the sealed test.   python3 hidden_tables.py TEST.json SHORT.json LONG.json ABLATION.json PAPER_DIR
Every number in the text is a macro in numbers_hidden.tex."""
import json,sys
T,S,L,A=(json.load(open(f)) for f in sys.argv[1:5]);O=sys.argv[5];NAME=dict(ours='Fragility memory',gru='GRU',ssm='State-space model',transformer='Transformer',fpa='First Passage Attention',nomem='No memory',gbm='Boosted trees',loglinear='Log-linear')
F=lambda x:'--' if x is None else r'$<\!-9$' if x<-9 else f'{x:.2f}'.replace('-','$-$')
get=lambda J,g,k,m:(J.get(g,{}).get(k,{}).get('models',{}).get(m) or {}).get('d2')
def table(J,cols,models,f,total=None,seeds=False):
    best={c:max((get(J,*c,m) for m in models if get(J,*c,m) is not None),default=None) for c in cols};R=[]
    for m in models:
        n,mode=m.split('|');v=[get(J,*c,m) for c in cols]
        if all(x is None for x in v): continue
        R.append((mode,' & '.join([NAME.get(n,n)]+['\\textbf{%s}'%F(x) if x is not None and x==best[c] else F(x) for x,c in zip(v,cols)])+r' \\'))
    return R
G=[('A','fall>0.04'),('A','fall>0.07'),('A','rise>0.04'),('B','fall>0.04'),('B','rise>0.04'),('C','fall>0.04'),('C','rise>0.04')];order=['ours','ssm','gru','transformer','fpa','gbm','loglinear','nomem'];M=[f'{n}|{k}' for k in('calm','all') for n in order];R=table(T,G,M,F)
head=r'\begin{tabular}{l*{7}{r}}\toprule & \multicolumn{3}{c}{In the fit} & \multicolumn{2}{c}{New crypto contracts} & \multicolumn{2}{c}{Stocks, commodities} \\ \cmidrule(lr){2-4}\cmidrule(lr){5-6}\cmidrule(lr){7-8} & falls $>$4\% & $>$7\% & rises $>$4\% & falls $>$4\% & rises $>$4\% & falls $>$4\% & rises $>$4\% \\ \midrule'
open(f'{O}/tab_main.tex','w').write('\n'.join([head,r'\multicolumn{8}{l}{\emph{Trained on calm hours only}} \\']+[r for k,r in R if k=='calm']+[r'\midrule \multicolumn{8}{l}{\emph{Trained on all hours}} \\']+[r for k,r in R if k=='all']+[r'\bottomrule\end{tabular}']))
n={};f2=lambda x:f'{x:.2f}'.replace('-','$-$')
def gap(nm,J,g,k,key):
    z=J.get(g,{}).get(k,{}).get('gaps',{}).get(key)
    if z: n[nm]='%s [%s, %s]'%tuple(f2(x) for x in z['gap']);n[nm+'riv']=NAME[z['rival'].split('|')[0]];n[nm+'score']=f2(get(J,g,k,z['rival']))
W=dict(A='seen',B='new',C='other');K={'fall>0.04':'fall','fall>0.07':'deep','rise>0.04':'rise'}
for g in W:
    for k in K:
        for mode in('calm','all'):
            d=get(T,g,k,f'ours|{mode}')
            if d is not None: n[f'{W[g]}{K[k]}{mode}']=f2(d)
            for pool,t in((f'best {mode}','own'),('best any','any')): gap(f'{W[g]}{K[k]}{mode}{t}',T,g,k,f'ours|{mode} - {pool}')
        r=T.get(g,{}).get(k)
        if r: n[f'{W[g]}{K[k]}hours']=f"{r['hours']:,}".replace(',','{,}');n[f'{W[g]}{K[k]}days']=str(r['days'])
for J,t in((S,'short'),(L,'long')):
    for k in('fall>0.04','rise>0.04'):
        for mode in('calm','all'):
            d=get(J,'A',k,f'ours|{mode}')
            if d is not None: n[f'{t}{K[k]}{mode}']=f2(d)
            for pool,u in((f'best {mode}','own'),('best any','any')): gap(f'{t}{K[k]}{mode}{u}',J,'A',k,f'ours|{mode} - {pool}')
AB=[('ours','Full layer'),('ours-fresh','Crowd redrawn at every step'),('ours-nospeed','No speed law'),('ours-noadapt','Level not learned from failures'),('ours-nocap','Evidence does not fade with exposure'),('ours-nocorrect','No correction of the crowd')];C=[('A','fall>0.04'),('A','rise>0.04'),('B','fall>0.04'),('B','rise>0.04'),('C','fall>0.04'),('C','rise>0.04')];rows=[]
for m,nm in AB: rows.append(' & '.join([nm]+[F(get(A,*c,m+'|all')) for c in C])+r' \\')
open(f'{O}/tab_ablation.tex','w').write('\n'.join([r'\begin{tabular}{l*{6}{r}}\toprule & \multicolumn{2}{c}{In the fit} & \multicolumn{2}{c}{New crypto} & \multicolumn{2}{c}{Stocks, commodities} \\ & falls & rises & falls & rises & falls & rises \\ \midrule']+rows+[r'\bottomrule\end{tabular}']))
C2=[('A','fall>0.04'),('A','rise>0.04')];rows=[]
for m in M:
    v=[get(S,*c,m) for c in C2]+[get(L,*c,m) for c in C2]
    if any(x is not None for x in v): rows.append(' & '.join([NAME[m.split('|')[0]]+', '+m.split('|')[1]]+[F(x) for x in v])+r' \\')
open(f'{O}/tab_short.tex','w').write('\n'.join([r'\begin{tabular}{l*{4}{r}}\toprule & \multicolumn{2}{c}{One month of training} & \multicolumn{2}{c}{Twelve-hour paths} \\ & falls & rises & falls & rises \\ \midrule']+rows+[r'\bottomrule\end{tabular}']))
open(f'{O}/numbers_hidden.tex','w').write('% written by hidden_tables.py\n'+''.join('\\newcommand{\\h%s}{%s}\n'%(k,v) for k,v in n.items()));print(len(n),'numbers')
