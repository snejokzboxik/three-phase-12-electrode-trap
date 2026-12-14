import numpy as np,pandas as pd,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from pathlib import Path
import json
P=Path(__file__).parent; F=P/'figures';F.mkdir(exist_ok=True)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.spines.top':False,'axes.spines.right':False,'axes.labelsize':10,'axes.titlesize':10,'figure.dpi':150,'savefig.dpi':300,'pdf.fonttype':42,'svg.fonttype':'none','axes.linewidth':.8,'xtick.direction':'out','ytick.direction':'out','legend.frameon':False})
c=['#969696','#E69F00','#0072B2'];catcolors={'new_pair':'#0072B2','classic':'#009E73','random_spectrum':'#D55E00','FEM_h50_sym':'#CC79A7','both_helicities':'#56B4E9'};names={'new_pair':'Two-mode pairs','classic':'Classical fields','random_spectrum':'3–5 harmonics','FEM_h50_sym':'12-rod FEM spectrum','both_helicities':'Mixed helicities'}
f=pd.read_csv(P/'final_summary.csv');s=pd.read_csv(P/'holdout_slow_summary.csv');m=pd.read_csv(P/'mixed_external/slow_summary.csv');mg=pd.read_csv(P/'mixed_external/summary.csv');j=f.merge(s[['id','slow0_err','slowmu_err']],on='id',how='left');j['bare']=j.slow0_err.fillna(j.M0_err);j['micro']=j.slowmu_err.fillna(j.Mmu_err);j['full']=j.hybrid_err
m=m.assign(bare=m.slow0_err,micro=m.slowmu_err,full=m.slowfull_err,rf128=m.rf,hybrid=m.slowfull,hybrid_err=m.slowfull_err);allf=pd.concat([j,m],ignore_index=True)
def save(fig,name):
 for ext in ['pdf','svg','png']:fig.savefig(F/f'{name}.{ext}',bbox_inches='tight',pad_inches=.08)
 plt.close(fig)
def mark(ax,s):ax.text(-.09,1.055,s,transform=ax.transAxes,fontweight='bold',va='bottom')
fig,axs=plt.subplots(1,2,figsize=(8,3.8),layout='constrained');pairs=json.loads((P/'protocol.json').read_text())['pairs']
for k,ax in enumerate(axs):
 a=np.full((7,13),np.nan)
 for i,(p,n) in enumerate(pairs):a[p-2,n-2]=f.loc[f.id==2*i+k,'hybrid_err'].iloc[0]
 im=ax.imshow(a,origin='lower',extent=(1.5,14.5,1.5,8.5),cmap='RdBu_r',norm=TwoSlopeNorm(vmin=-22,vcenter=0,vmax=22),aspect='equal');ax.set(xticks=range(2,15,2),yticks=range(2,9),xlabel='Additional order $n$',ylabel='Leading order $p$',title=['Weaker drive: $g/g_0=0.65$, $\\beta=0.65$','Stronger drive: $g/g_0=2$, $\\beta=1.15$'][k]);mark(ax,'(a)' if k==0 else '(b)')
 for i,(p,n) in enumerate(pairs):ax.text(n,p,str(int(round(a[p-2,n-2]))),ha='center',va='center',fontsize=6,color='white' if abs(a[p-2,n-2])>12 else '#222222')
fig.colorbar(im,ax=axs,label='Prediction − RF (percentage points)',shrink=.8);save(fig,'Fig01_pair_error_atlas')
fig,axs=plt.subplots(1,2,figsize=(8,3.7),layout='constrained')
for ax,err,title in [(axs[0],'bare','Uncorrected model'),(axs[1],'full','Effective-domain model')]:
 ax.plot([0,100],[0,100],color='#aaaaaa',ls='--',lw=1,zorder=0)
 for cat,d in allf.groupby('category',sort=False):ax.scatter(d.rf128,d.rf128+d[err],s=22,alpha=.75,edgecolor='none',color=catcolors[cat],label=names[cat])
 ax.set(xlim=(-2,102),ylim=(-2,102),aspect='equal',xlabel='Full RF retention (%)',ylabel='Predicted retention (%)',title=title);ax.grid(alpha=.15);mark(ax,'(a)' if ax==axs[0] else '(b)')
axs[1].legend(loc='upper left',fontsize=7.1);save(fig,'Fig02_prediction_parity')
fig,ax=plt.subplots(figsize=(7.8,3.5),layout='constrained');cats=list(catcolors);xx=np.arange(len(cats));w=.24
for i,col in enumerate(['bare','micro','full']):
 v=[allf[allf.category==ca][col].abs().mean() for ca in cats];bars=ax.bar(xx+(i-1)*w,v,w,color=c[i],label=['Bare pseudopotential','Micromotion','Micromotion + adiabaticity'][i]);ax.bar_label(bars,fmt='%.1f',fontsize=7,padding=2)
ax.set(xticks=xx,xticklabels=['32 pairs','Classical','Random','FEM','Mixed'],ylabel='Mean absolute error (pp)',ylim=(0,39));ax.legend(ncol=3,loc='upper right',fontsize=8);ax.grid(axis='y',alpha=.15);save(fig,'Fig03_mae_by_class')
# Effective domain examples in a polar-unstructured (Cartesian) map; common scale relative to leading field.
rows=json.loads((P/'protocol.json').read_text())['rows'];fig,axs=plt.subplots(1,3,figsize=(8.6,3),layout='constrained');x=np.linspace(-1,1,401);z=x[None,:]+1j*x[:,None];r=abs(z)
for ax,ii in zip(axs,[89,104,105]):
 q=rows[ii];a=b=d=e=np.zeros_like(z,dtype=complex);a=a.copy();b=b.copy();d=d.copy();e=e.copy()
 for k,ar,ai,br,bi in q['terms']:
  aa=complex(ar,ai);bb=complex(br,bi);a+=aa*z**(k-1);b+=bb*z**(k-1);d+=(k-1)*aa*z**(k-2);e+=(k-1)*bb*z**(k-2)
 W=(abs(a)**2+abs(b)**2)/q['g']**2;mu=r+abs(a)+abs(b);chi=abs(d)+abs(e);w=np.ma.masked_where(r>1,W);im=ax.pcolormesh(x,x,w,cmap='viridis',shading='auto',vmin=0,vmax=2.2,rasterized=True);ax.contour(x,x,r,levels=[1],colors='black',linestyles='--',linewidths=.8);ax.contour(x,x,mu,levels=[1],colors='white',linewidths=1.2)
 if chi.min()<.244<chi.max():ax.contour(x,x,np.where(r<1,chi,np.nan),levels=[.244],colors='#E69F00',linewidths=1.1)
 ax.set(aspect='equal',xlabel='$x/R$',ylabel='$y/R$',xticks=[-1,0,1],yticks=[-1,0,1],title=['Random spectrum','12 rods: rotating','12 rods: standing'][list([89,104,105]).index(ii)])
fig.colorbar(im,ax=axs,label='$\\Psi/E_*$',shrink=.85,extend='max');save(fig,'Fig04_effective_domain')
fig,axs=plt.subplots(1,2,figsize=(7.7,3.4),layout='constrained',sharey=True)
for ax,kind in zip(axs,['R','S']):
 d=f[(f.category=='FEM_h50_sym')&f.label.str.contains('FEM '+kind)];xx=np.arange(3);w=.25
 for i,(col,label,color) in enumerate([('rf128','Full RF','#444444'),('Mfull','Energy bound','#E69F00'),('hybrid','Slow flow + domain','#0072B2')]):ax.bar(xx+(i-1)*w,d[col],w,label=label,color=color)
 ax.set(xticks=xx,xticklabels=['0.65','1','2'],xlabel='$g/g_0$',ylabel='Retention (%)',title='Rotating (R)' if kind=='R' else 'Standing (S)',ylim=(0,105));ax.grid(axis='y',alpha=.15);mark(ax,'(a)' if kind=='R' else '(b)')
axs[0].legend(fontsize=7.7,loc='lower left');save(fig,'Fig05_twelve_rod_validation')
fig,axs=plt.subplots(1,2,figsize=(7.7,3.4),layout='constrained');prim=pd.read_csv(P/'summary.csv');dop=pd.read_csv(P/'integrator_control.csv');ax=axs[0];ax.scatter(prim.rf128,prim.rf64-prim.rf128,s=20,color='#0072B2',label='106 cases: 64 vs 128');ax.scatter(mg.rf128,mg.rf64-mg.rf128,s=24,color='#D55E00',marker='s',label='24 mixed: 64 vs 128');ax.axhline(0,color='#666666',lw=.8);ax.set(xlabel='Yoshida-128 retention (%)',ylabel='Difference (pp)',title='RF step refinement');ax.legend(fontsize=7.5);ax.grid(alpha=.15);mark(ax,'(a)');ax=axs[1];ax.scatter(dop.yoshida,dop.delta_pp,color='#009E73',s=30);ax.axhline(0,color='#666666',lw=.8);ax.set(xlabel='Yoshida-128 retention (%)',ylabel='DOP853 − Yoshida (pp)',title='Independent RF time integrator');ax.grid(alpha=.15);mark(ax,'(b)');save(fig,'Fig06_numerical_controls')
