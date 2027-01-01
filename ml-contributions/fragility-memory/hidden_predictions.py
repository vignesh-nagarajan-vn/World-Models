"""Outcome of every prediction in protocol_hidden.json. Written before the test was scored.   python3 hidden_predictions.py MAIN.json SHORT.json LONG.json ABLATION.json PAPER_DIR"""
import json,sys,os
M,S,L,A=(json.load(open(f)) for f in sys.argv[1:5]);P=json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)),'protocol_hidden.json')))['predictions'];F='fall>0.04';R='rise>0.04'
d=lambda J,g,k,m:J[g][k]['models'][m]['d2']
def gap(J,g,k,mode,pool): z=J[g][k]['gaps'][f'ours|{mode} - best {pool}'];return z['gap'],d(J,g,k,f'ours|{mode}'),d(J,g,k,z['rival']),z['rival']
def ci(J,g,k,mode,pool): (x,lo,hi),o,r,n=gap(J,g,k,mode,pool);return lo>0,f'{o:.2f} and {r:.2f} ({n.replace("|",", ")}), gap {x:.2f} [{lo:.2f}, {hi:.2f}]'
def pt(J,g,k,mode,pool): (x,lo,hi),o,r,n=gap(J,g,k,mode,pool);return o>=r,f'{o:.2f} and {r:.2f} ({n.replace("|",", ")}), gap {x:.2f} [{lo:.2f}, {hi:.2f}]'
O=dict(H1=ci(M,'A',F,'calm','calm'),H2=pt(M,'A',F,'calm','any'),H3=ci(M,'A',F,'all','any'),H4=ci(M,'A',R,'calm','any'),H5=ci(M,'B',F,'calm','calm'),H6=pt(M,'B',F,'all','any'),H7=ci(M,'B',R,'all','any'),H8=pt(M,'C',F,'calm','calm'),H9=pt(M,'C',R,'calm','calm'),H10=ci(S,'A',F,'calm','any'))
z=M['A'][F]['gaps']['ours|calm - best any'];o,r=d(S,'A',F,'ours|calm'),d(M,'A',F,z['rival']);O['H11']=(o>=r,f'{o:.2f} and {r:.2f} ({z["rival"].replace("|",", ")})')
o=d(L,'A',F,'ours|all');q={m:v['d2'] for m,v in L['A'][F]['models'].items() if m.split('|')[0] in('gru','ssm')};b=max(q,key=q.get);O['H12']=(o>q[b],f'{o:.2f} and {q[b]:.2f} ({b.replace("|",", ")})')
m=lambda n:(d(A,'A',F,n+'|all')+d(A,'B',F,n+'|all'))/2;c={n:m('ours')-m('ours-'+n) for n in('fresh','nospeed','nocorrect')};O['H13']=(c['fresh']>=.03 and c['nospeed']>=.03 and abs(c['nocorrect'])<.02,f"cost: crowd redrawn {c['fresh']:.3f}, no speed law {c['nospeed']:.3f}, no correction {c['nocorrect']:.3f}")
tex=lambda s:s.replace('%',r'\%').replace(' -',' $-$').replace('[-','[$-$').replace('> ','$>$ ');out=[]
for k,t in P.items(): print(k,'HELD ' if O[k][0] else 'FAILED',O[k][1],'|',t);out.append(f"{k} & {tex(t)} & {tex(O[k][1])} & {'held' if O[k][0] else 'failed'} "+r'\\')
open(sys.argv[5]+'/tab_hpred.tex','w').write('\n'.join([r'\begin{tabular}{l>{\raggedright\arraybackslash}p{.44\linewidth}>{\raggedright\arraybackslash}p{.38\linewidth}l}\toprule & Prediction & Ours, rival & \\ \midrule']+out+[r'\bottomrule\end{tabular}']));h=sum(v[0] for v in O.values());open(sys.argv[5]+'/tab_hpred_count.tex','w').write('\\newcommand{\\hpred}{%d}\\newcommand{\\hheld}{%d}\n'%(len(P),h));print(h,'of',len(P),'held')
