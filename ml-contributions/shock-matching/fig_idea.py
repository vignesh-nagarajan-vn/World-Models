"""Figure 1: the same model error read vertically and horizontally, and what that does to per-example gradients.  python fig_idea.py   (about a minute)"""
import os
os.environ.setdefault('XLA_FLAGS','--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1')
import jax,jax.numpy as jnp,numpy as np,matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
import train as T;from domains import DOMAINS,roll
P='../../paper/shock-matching/';BLUE,ORANGE,INK,GREY='#257de0','#f47230','#191919','#666666'
plt.rcParams.update({'font.size':8,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#9c9c9c','axes.linewidth':.6,'xtick.color':GREY,'ytick.color':GREY,'axes.labelcolor':INK,'text.color':INK,'font.family':'sans-serif','pdf.fonttype':42,'legend.frameon':False})
fig,ax=plt.subplots(1,2,figsize=(3.35,1.75));D=DOMAINS['spiral'];x=D.sample(jax.random.PRNGKey(3),400,.8);B=D.behave_true(D.inputs(x));U=jnp.linspace(.02,.3,281)
Y=np.array(jax.vmap(lambda B,x:jax.vmap(lambda u:roll(D,B,dict(x,u=u),x['u']*0)[0])(U))(B,x));j=int(np.argmax([np.diff(y).max() if y[0]<.06 and .09<U[np.argmax(np.diff(y))]<.2 else 0 for y in Y]));one=jax.tree.map(lambda v:v[j],x);b=B[j];f=jax.vmap(lambda u,b:roll(D,b,dict(one,u=u),0.)[0],(0,None))
t=100*np.array(f(U,b));m=100*np.array(f(U,b.at[:,0].add(.012)));ax[0].plot(100*U,t,color=INK,lw=1.6);ax[0].plot(100*U,m,color='#9c9c9c',lw=1.6);ju=int(np.argmax(np.diff(t)));jm=int(np.argmax(np.diff(m)));k=(ju+jm)//2+1
ax[0].annotate('',(100*U[k],t[k]-1),(100*U[k],m[k]+1),arrowprops=dict(arrowstyle='<->',color=ORANGE,lw=1.4));h=m[k]+.55*(t[k]-m[k]);iu,im=np.searchsorted(t,h+12),np.searchsorted(m,h+12);ax[0].plot([100*U[iu],100*U[im]],[h+12]*2,color=BLUE,lw=3,solid_capstyle='butt',zorder=5)
ax[0].text(100*U[k]+1.6,m[k]+.3*(t[k]-m[k]),'outcome\nerror',color=INK,fontsize=6.5,va='center');ax[0].text(100*U[iu]-1,h+12,'shock\nerror',color=INK,fontsize=6.5,va='center',ha='right');ax[0].legend([plt.Line2D([],[],color=INK,lw=1.6),plt.Line2D([],[],color='#9c9c9c',lw=1.6)],['truth','model'],fontsize=6.5,loc='lower right',handlelength=1.2,borderpad=0);ax[0].set_xlabel('shock (%)');ax[0].set_ylabel('final price drop (%)');ax[0].set_ylim(0,None)
x=D.sample(jax.random.PRNGKey(4),6000,.8);Bt=D.behave_true(D.inputs(x))
g=np.array(jax.vmap(lambda B,x:jnp.linalg.norm(jax.grad(lambda B:roll(D,B,x)[0])(B)))(Bt,x));s=np.array(jax.vmap(lambda B,x:jax.jvp(lambda c:roll(D,B,x,c)[0],(0.,),(1.,))[1])(Bt,x));print('contexts with s > 10:',(s>10).mean())
ax[1].scatter(s,g/np.median(g),s=3,color=ORANGE,lw=0,alpha=.5,rasterized=True);ax[1].scatter(s,(g/s)/np.median(g/s),s=3,color=BLUE,lw=0,alpha=.5,rasterized=True);ax[1].set_xscale('log');ax[1].set_yscale('log');ax[1].set_xlabel('amplification $s$');ax[1].set_ylabel('gradient, over median')
q=np.quantile(s,.97);ax[1].text(.03,.97,'outcome error',transform=ax[1].transAxes,fontsize=6.5,va='top');ax[1].text(.03,.97,'',transform=ax[1].transAxes)
h=[plt.Line2D([],[],marker='o',ls='',ms=4,color=c) for c in(ORANGE,BLUE)];ax[1].texts[0].remove();ax[1].legend(h,['outcome error','shock error'],fontsize=6.3,loc='upper left',handletextpad=0,borderpad=0,bbox_to_anchor=(0,1.06))
for a in ax: a.tick_params(length=2,labelsize=6.5);a.xaxis.label.set_size(7);a.yaxis.label.set_size(7)
fig.tight_layout(pad=.3,w_pad=.8);fig.savefig(P+'fig_idea.pdf',dpi=300,bbox_inches='tight',pad_inches=.02);fig.savefig('/tmp/claude-0/s/888076045700/scratchpad/fig_idea.png',dpi=220)
print('gradient max over median: outcome %.0f, shock %.0f'%((g/np.median(g)).max(),(g/s/np.median(g/s)).max()),'slope',np.polyfit(np.log(s),np.log(g),1)[0],np.polyfit(np.log(s),np.log(g/s),1)[0])
