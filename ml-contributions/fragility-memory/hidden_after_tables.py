"""Tables of the checks after the sealed test.   python3 hidden_after_tables.py AFTER.json TRANSFER.json ALL124.json PAPER_DIR"""
import json,sys
A,X,C=(json.load(open(f)) for f in sys.argv[1:4]);O=sys.argv[4];N=dict(ours='Fragility memory',gru='GRU',ssm='State-space model',transformer='Transformer',fpa='First Passage Attention',nomem='No memory',gbm='Boosted trees',loglinear='Log-linear')
f=lambda x:r'$<\!-9$' if x<-9 else f'{x:.2f}'.replace('-','$-$');nm=lambda m:N[m.split('|')[0]]+', '+m.split('|')[1];R=[]
G=[(g,k) for g in 'ABC' for k in('fall>0.04','rise>0.04')];row=lambda t,v:R.append(t+' & '+' & '.join(v)+r' \\')
row('Best rival',[N[A[g][k]['best'].split('|')[0]] for g,k in G]);R.append(r'\midrule')
for d in('0','1','3','5','10'):
    row('All days' if d=='0' else f'Without the worst {d} day'+'s'*(d!='1'),['/'.join(f(A[g][k]['days'][d][m]) for m in('calm','all','best')) for g,k in G])
R.append(r'\midrule')
for q in('Q1','Q2','Q3','Q4'): row('Quarter '+q[1],['/'.join(f(v) for m,v in A[g][k]['quarters'][q].items() if m!='hours') for g,k in G])
R.append(r'\midrule')
def lv(g,k): L=A[g][k]['level'];b=max((m for m in L if not m.startswith('ours')),key=L.get);return '/'.join(f(x) for x in(L['ours|calm'],L['ours|all'],L[b]))
row('Totals set right',[lv(g,k) for g,k in G]);R.append(r'\midrule')
for m in('calm','all'): row(f'Gap, {m}, resampling contracts',['%s [%s, %s]'%tuple(f(x) for x in A[g][k]['by_contract'][f'ours|{m}']) for g,k in G])
for m in('calm','all'): row(f'Contracts won, {m}',['%d of %d'%tuple(A[g][k]['won_contracts'][f'ours|{m}']) for g,k in G])
open(f'{O}/tab_after.tex','w').write('\n'.join([r'\begin{tabular}{l*{6}{r}}\toprule & \multicolumn{2}{c}{In the fit} & \multicolumn{2}{c}{New crypto} & \multicolumn{2}{c}{Stocks, commodities} \\ & falls & rises & falls & rises & falls & rises \\ \midrule']+R+[r'\bottomrule\end{tabular}']))
V=[(g,k) for g in('T1','T2') for k in('fall>0.04','rise>0.04')];R=[];M=[f'{n}|{m}' for m in('calm','all') for n in('ours','ssm','gru','transformer','fpa','gbm','loglinear','nomem')];get=lambda g,k,m:X[g][k]['models'][m]['d2'];B={c:max(get(*c,m) for m in M) for c in V}
for m in M: R.append(nm(m)+' & '+' & '.join((r'\textbf{%s}' if get(*c,m)==B[c] else '%s')%f(get(*c,m)) for c in V)+r' \\'+(r' \midrule' if m=='nomem|calm' else ''))
open(f'{O}/tab_transfer.tex','w').write('\n'.join([r'\begin{tabular}{l*{4}{r}}\toprule & \multicolumn{2}{c}{June to October 2024} & \multicolumn{2}{c}{March to June 2024} \\ & falls & rises & falls & rises \\ \midrule']+R+[r'\bottomrule\end{tabular}']))
for h,k in(('X1','fall>0.04'),('X2','rise>0.04')):
    a={m:(get('T1',k,m)+get('T2',k,m))/2 for m in M};b=max((m for m in M if not m.startswith('ours')),key=a.get);print(h,'HELD' if a['ours|all']>=a[b] else 'FAILED','ours all %.3f, ours calm %.3f, best rival %s %.3f'%(a['ours|all'],a['ours|calm'],b,a[b]))
for k in('fall>0.04','rise>0.04'): c=C['C'][k];print('all 124',k,c['hours'],{m:v['d2'] for m,v in sorted(c['models'].items(),key=lambda x:-x[1]['d2'])[:4]},{a:v['gap'] for a,v in c['gaps'].items()})
