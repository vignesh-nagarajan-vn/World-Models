"""Figure for the write-up, from results/*.json. python figures.py"""
import json,os,numpy as np,matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
R='results/';INK,SUB,GRID='#191919','#666666','#e6e6e6';B,O,A='#257de0','#f47230','#00b894'
plt.rcParams.update({'font.size':9,'text.color':INK,'axes.labelcolor':SUB,'xtick.color':SUB,'ytick.color':SUB,'axes.edgecolor':'#bbbbbb','font.family':'DejaVu Sans'})
def ax_(a,t): a.spines[['top','right']].set_visible(False);a.grid(axis='y',color=GRID,lw=.6);a.set_axisbelow(True);a.tick_params(length=0);a.set_title(t,loc='left',fontsize=9.5,color=INK,fontweight='bold')
def lab(a,x,y,s,**k): a.annotate(s,(x,y),xytext=k.pop('off',(6,0)),textcoords='offset points',va='center',fontsize=8,color=INK,**k)
s1=json.load(open(R+'synth_s1.json'));s2=json.load(open(R+'synth_s2.json'));real={}
for p in('maker','liquity'):
    for m in('_L0.1','_L0.3',''):
        if os.path.exists(f'{R}real_{p}{m}.json'): real[p,{'_L0.1':.1,'_L0.3':.3,'':1.}[m]]=json.load(open(f'{R}real_{p}{m}.json'))
f,((a,b),(c,d))=plt.subplots(2,2,figsize=(10,7.4))
C=s1['criticality'];x=[float(k) for k in C];ax_(a,'a  Near criticality, the worst case explodes, the average does not')
a.plot(x,[v['worst'] for v in C.values()],'-o',color=O,lw=2,ms=5);a.plot(x,[v['average'] for v in C.values()],'-o',color=B,lw=2,ms=5);a.set_yscale('log');a.set_xlabel('branching ratio λ');a.set_ylabel('cascade error / agent error');a.axvline(1,color='#bbbbbb',lw=1,ls=':')
lab(a,x[-1],C[list(C)[-1]]['worst'],'worst shock',off=(-6,12),ha='right');lab(a,x[-1],C[list(C)[-1]]['average'],'average shock',off=(-6,12),ha='right')
Hz=s1['horizon'];x=[int(k) for k in Hz];ax_(b,'b  The usual bound grows with the horizon, the average error does not')
for k,col,n in(('lipschitz_bound',A,'Lipschitz bound'),('worst',O,'worst shock'),('average',B,'average shock')): v=[q[k] for q in Hz.values()];b.plot(x,v,'-o',color=col,lw=2,ms=5);lab(b,x[-1],v[-1],n,off=(-8,9 if k!='lipschitz_bound' else 2),ha='right')
b.set_xscale('log',base=2);b.set_yscale('log');b.set_xticks(x,x);b.set_xlabel('rounds of the cascade');b.set_ylabel('error / agent error')
ax_(c,'c  Exact rules win once agent error is small (synthetic books)');z=[float(k)*100 for k in s2];g=lambda n:[np.mean(v[n]) for v in s2.values()]
for n,col,ls,t in(('Exact rules on noisy agents',B,'-','exact rules'),('Set encoder, every position',O,'-','set encoder'),('Boosted trees, threshold histogram',A,'-','boosted trees')): c.plot(z,g(n),ls,marker='o',color=col,lw=2,ms=5,label=t)
c.set_xlabel('error in liquidation thresholds (points of price drop)');c.set_ylabel('mean absolute error');c.set_ylim(0);c.legend(frameon=False,fontsize=8,loc='upper left')
ax_(d,'d  Real books, 2022 to 2024: error minus that of exact rules + learned agents');d.grid(axis='y',visible=False);d.grid(axis='x',color=GRID,lw=.6);rows=[('Exact rules, unchanged book','unchanged book',B),('Set encoder, 256 largest positions','set encoder',O),('Boosted trees, threshold histogram','boosted trees',A)];y=0;tk=[]
for (p,m),r in real.items():
    for i,(n,t,col) in enumerate(rows): q=[-v for v in r['point'][n]['hybrid_minus_it']];yy=y-i*.24;d.plot([q[2],q[1]],[yy,yy],color=col,lw=2,solid_capstyle='round');d.plot(q[0],yy,'o',color=col,ms=5,label=t if y==0 else None)
    tk.append((y-.24,f"{'MakerDAO' if p=='maker' else 'Liquity'}, impact ×{m:g}"));y-=1
d.axvline(0,color=INK,lw=.8);d.set_yticks([t[0] for t in tk],[t[1] for t in tk]);d.set_xlabel('positive: exact rules + learned agents are better (95% interval)');d.legend(frameon=False,fontsize=8,loc='lower right')
f.tight_layout(h_pad=2.2,w_pad=2);f.savefig(R+'backward_error.png',dpi=200);f.savefig(R+'backward_error.pdf')
