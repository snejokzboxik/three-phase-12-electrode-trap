from pathlib import Path
import pandas as pd,numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
D=Path(__file__).resolve().parents[1];a=pd.read_csv(D/'data/confirmation.csv');b=pd.read_csv(D/'data/discovery.csv');r=pd.read_csv(D/'data/v7_retrospective.csv');c=pd.read_csv(D/'data/convergence.csv')
plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'svg.fonttype':'none','savefig.dpi':240})
colors=['#0072B2','#D55E00','#009E73'];
def save(fig,n):
 for ext in ['pdf','svg','png']:fig.savefig(D/'figures'/f'{n}.{ext}',bbox_inches='tight',pad_inches=.08)
 plt.close(fig)
fig,axs=plt.subplots(2,3,figsize=(10,5.6),sharex=True,sharey=True,layout='constrained')
for i,e in enumerate([.5,1.5]):
 for j,(p,n) in enumerate([(2,5),(4,6),(6,9)]):
  ax=axs[i,j];g=b[(b.eta==e)&(b.p==p)&(b.n==n)];
  for k,s in enumerate([.5,1,2]):
   x=g[g.scale==s].sort_values('b');base=x.loc[x.b==0,'retention_pct'].iloc[0];ax.plot(x.b/10,x.retention_pct-base,'o-',ms=3,lw=1.2,color=colors[k],label=f'×{s:g}');row=a[(a.eta==e)&(a.p==p)&(a.n==n)&(a.scale==s)].iloc[0];ax.plot(row.new/10,row.new_minus_base_pp,'*',ms=8,color=colors[k],mec='black',mew=.35)
  ax.axhline(0,color='.55',lw=.8);ax.set_title(f'({p},{n}), η={e:g}');ax.grid(alpha=.18)
  if j==0:ax.set_ylabel('Retention gain (pp)')
  if i==1:ax.set_xlabel('Field ratio β')
axs[0,0].legend(frameon=False,fontsize=8);fig.suptitle('Discovery scan (lines); independent energy-rule confirmation (stars)',fontsize=11);save(fig,'Fig01_scan')
fig,ax=plt.subplots(figsize=(7,6.6),layout='constrained');y=np.arange(len(a));
for name,dy,col,label,marker in [('old',-.14,colors[0],'Gradient-only rule','o'),('new',.14,colors[1],'Energy-limited rule','s')]:
 z=a[f'{name}_minus_base_pp'];ax.errorbar(z,y+dy,xerr=[z-a[f'{name}_minus_base_lo'],a[f'{name}_minus_base_hi']-z],fmt=marker,color=col,ms=4,capsize=2,label=label)
ax.axvline(0,color='.5',lw=.9);ax.set_yticks(y,[f'η={x.eta:g} ({x.p},{x.n}) ×{x.scale:g}' for x in a.itertuples()]);ax.invert_yaxis();ax.set_xlabel('Independent retention gain (pp)');ax.grid(axis='x',alpha=.2);ax.legend(frameon=False,loc='lower right');save(fig,'Fig02_independent')
fig,axs=plt.subplots(1,2,figsize=(9,3.8),layout='constrained');y=np.arange(len(r));ax=axs[0];ax.scatter(r.old_beta,y,label='Gradient only',color=colors[0]);ax.scatter(r.new_beta,y,label='Energy-limited',color=colors[1],marker='s');ax.set_yticks(y,[f'({x.p},{x.n}) ×{x.scale:g}' for x in r.itertuples()]);ax.invert_yaxis();ax.set_xlabel('Selected β');ax.legend(frameon=False,fontsize=8);ax=axs[1];
for name,dy,col,marker in [('old',-.13,colors[0],'o'),('new',.13,colors[1],'s')]:
 z=r[f'{name}_gain_pp'];ax.errorbar(z,y+dy,xerr=[z-r[f'{name}_gain_lo'],r[f'{name}_gain_hi']-z],fmt=marker,ms=4,color=col,capsize=2)
ax.axvline(0,color='.5',lw=.8);ax.set_yticks(y,[]);ax.invert_yaxis();ax.set_xlabel('Retention gain (pp)');fig.suptitle('V7 low-energy cases: retrospective check (η=0.25)');save(fig,'Fig03_v7_retro')
fig,ax=plt.subplots(figsize=(6,3.2),layout='constrained');
for k,(method,g) in enumerate(c.groupby('method')):ax.scatter(np.arange(len(g)),g.delta_pp,s=10,alpha=.7,label=method,color=colors[k]);
ax.axhline(0,color='.5',lw=.8);ax.set_xlabel('Selected regime / amplitude index');ax.set_ylabel('Retention minus Yoshida-128 (pp)');ax.legend(frameon=False);save(fig,'Fig04_convergence')
