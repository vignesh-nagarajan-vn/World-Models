"""The first version of the layer, scored as it was and with the running hour hidden.   python3 hidden_history.py OUT_DIR   (run from results/)"""
import json,sys
N=dict(fragility='ours',gru='GRU',ssm='state-space',transformer='transformer',fpa='First Passage Attention',nomem='no memory',gbm='trees',loglinear='log-linear',preisach='Preisach')
c,s,h=json.load(open('corrected.json')),json.load(open('second.json')),json.load(open('hidden/scores.json'));V={'test1':c['perp']['long>0.04'],'new1':c['unseen']['long>0.04'],'test2':s['perp']['long>0.04'],'new2':s['unseen']['long>0.04']};R=[]
def row(E):
    g=lambda m:E[m]['d2'];o=g('fragility|calm');b={k:max((m for m in E if m.split('|')[0] in N and not m.startswith('fragility') and m.endswith(k)),key=g) for k in('calm','all')};f=lambda x:f'{x:.2f}'.replace('-','$-$');return [f(o)]+[f'{f(g(b[k]))} ({N[b[k].split("|")[0]]})' for k in('calm','all')]
for k,t in(('test1','June to October 2024'),('new1','\\quad new contracts'),('test2','March to June 2024'),('new2','\\quad new contracts')): R.append(' & '.join([t]+row(V[k]['events'])+row(h[k]['fall>0.04']['events']))+r' \\')
open(sys.argv[1]+'/tab_history.tex','w').write('\n'.join([r'\begin{tabular}{l rll rll}\toprule & \multicolumn{3}{c}{Earlier minutes of the hour in view} & \multicolumn{3}{c}{Hour hidden} \\ \cmidrule(lr){2-4}\cmidrule(lr){5-7} & ours & best rival, calm & best rival, all & ours & best rival, calm & best rival, all \\ \midrule']+R+[r'\bottomrule\end{tabular}']));print('\n'.join(R))
