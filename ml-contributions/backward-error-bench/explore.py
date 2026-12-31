"""EXPLORATORY, written after the frozen results were seen. Explains them; confirms nothing.   python explore.py BOOK_DIR"""
import sys,json,os,numpy as np,subprocess
H=os.path.dirname(os.path.abspath(__file__))
if len(sys.argv)>3:                                                        # one cell: rebuild the forecasts, keep the weekly pieces
    import real;p,m=sys.argv[2],float(sys.argv[3]);real.LMULT=m;real.analyse=lambda n,rows,test,out:(rows,test);rows,test=real.run(sys.argv[1],p,'2022-01-01','2024-12-02',None,True);test=[d for d in test if d in rows]
    o=[]
    for d in test:
        r=rows[d];n=r['n'];c,l1,ran=r['tc']
        e=abs(r['hy']-r['y']);b=(r['hy']-r['y'])
        o.append(dict(d=d,c=c,ran=ran,avg=l1/.49,worst=float(e.max()*n),lam=float(np.quantile(r['lamT'],.9)),n=float(n),bias_l=float(b.mean()),bias_f=float((r['ina']-r['y']).mean()),bias_u=float((r['per']-r['y']).mean()),y=float(r['y'].mean()),r_l=float(np.median(r['r'])),r_f=float(np.median(r['ri']))))
    json.dump(o,open(sys.argv[4],'w'));sys.exit()
from scipy.stats import spearmanr
sys.path.insert(0,H);import real;tmp=os.environ.get('TMPDIR','/tmp');cells=[(p,m) for p in('maker','liquity') for m in(.1,.3,1.)];env=dict(os.environ,OMP_NUM_THREADS='1');nm=lambda c:f"{'MakerDAO' if c[0]=='maker' else 'Liquity'} ×{c[1]:g}"
q=[(c,f'{tmp}/ex_{c[0]}_{c[1]}.json') for c in cells]
for i in(0,3): [x.wait() for x in[subprocess.Popen([sys.executable,H+'/explore.py',sys.argv[1],c[0],str(c[1]),f],env=env,cwd=H,stdout=subprocess.DEVNULL) for c,f in q[i:i+3]]]
W={c:json.load(open(f)) for c,f in q};J={c:json.load(open(f"{H}/results/real_{c[0]}{'' if c[1]==1 else f'_L{c[1]:g}'}.json"))['series'] for c in cells};o=['# Exploratory follow-ups','','Written after the frozen results were seen. They explain, they do not confirm. From `explore.py`.','']
def table(h,rows): o.extend(['| '+' | '.join(h)+' |','|'+' --- |'*len(h)]+['| '+' | '.join(map(str,r))+' |' for r in rows]+[''])
ci=lambda v:f'{v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}]';L,F,U='Exact rules, learned agents','Exact rules, frozen agents','Exact rules, unchanged book';E=lambda c,k,y='':np.array([v['error'][k] for d,v in J[c].items() if d[:4]==y or not y])
o+=['## Exact rules with frozen agents (nothing learned) against every rival','','Mean absolute error, frozen agents minus the rival.','']
riv=[k for k in next(iter(J[cells[0]].values()))['error'] if k not in(L,F)];table(['Rival',*map(nm,cells)],[(k,*(ci(real.boot(E(c,F)-E(c,k))) for c in cells)) for k in riv])
fr=[real.boot(E(c,F)-E(c,k)) for c in cells for k in riv if k not in('No cascade',U)];o+=[f'Against the four learned rivals: better in {sum(v[2]<0 for v in fr)} of {len(fr)} cells, unclear in {sum(v[1]<=0<=v[2] for v in fr)}, worse in {sum(v[1]>0 for v in fr)}.','']
o+=['## Learned minus frozen agents, by year',''];table(['Year',*map(nm,cells)],[(y,*(f"{(E(c,L,y)-E(c,F,y)).mean():+.3f}" for c in cells)) for y in('2022','2023','2024')])
o+=['## Bias: forecast minus truth, share of total impact','','Positive means too large a cascade.',''];table(['Model',*map(nm,cells)],[(n,*(f"{np.mean([w[k] for w in W[c]]):+.3f}" for c in cells)) for n,k in(('Learned agents','bias_l'),('Frozen agents','bias_f'),('Unchanged book','bias_u'))]+[('Mean true cascade',*(f"{np.mean([w['y'] for w in W[c]]):.3f}" for c in cells))])
o+=['## Does average error track criticality once the response range is taken out?','','Theorem C bounds average error by radius × range. Rank correlation with λ within each cell, over weeks.','']
sp=lambda f,c:f"{spearmanr([f(w) for w in W[c]],[w['lam'] for w in W[c]])[0]:+.2f}";table(['Quantity',*map(nm,cells)],[('Average error / radius',*(sp(lambda w:w['avg']/w['c'],c) for c in cells)),('Average error / (radius × range)',*(sp(lambda w:w['avg']/w['c']/w['ran'],c) for c in cells)),('Worst error / radius',*(sp(lambda w:w['worst']/w['c'],c) for c in cells))])
A=[w for c in cells for w in W[c]];rg=[('λ below 0.5',lambda w:w['lam']<.5),('0.5 to 1',lambda w:.5<=w['lam']<1),('1 to 3',lambda w:1<=w['lam']<3),('3 and above',lambda w:w['lam']>=3)];md=lambda f,g:f"{np.median([f(w) for w in A if g(w)]):.2f}"
table(['Regime, all cells pooled','Weeks','Average / radius','Average / (radius × range)','Worst / radius'],[(n,sum(map(g,A)),md(lambda w:w['avg']/w['c'],g),md(lambda w:w['avg']/w['c']/w['ran'],g),md(lambda w:w['worst']/w['c'],g)) for n,g in rg if any(map(g,A))])
open(H+'/results/exploratory.md','w').write('\n'.join(o));print('\n'.join(o))
