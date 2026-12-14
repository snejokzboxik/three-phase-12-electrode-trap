from pathlib import Path
import numpy as np,pandas as pd,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from model import *
D=Path(__file__).resolve().parents[1]/'data';F=D.parent/'figures';F.mkdir(exist_ok=True)
plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'axes.labelsize':9,'axes.titlesize':9,'legend.fontsize':8,'xtick.labelsize':8,'ytick.labelsize':8,'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none','savefig.dpi':300,'figure.constrained_layout.use':True,'lines.linewidth':1.65})
C={'plain':'#8C8C8C','micro':'#0072B2','local':'#D55E00','rf':'#202020','chi':'#009E73'}
labels={'plain':'Original pseudopotential','micro':'Micromotion aperture','local':'Combined radii'}
def save(fig,name):
 for ext in ['pdf','svg','png']:fig.savefig(F/f'{name}.{ext}',bbox_inches='tight',pad_inches=.05)
 plt.close(fig)
def panel(ax,x):ax.text(-.11,1.05,f'({x})',transform=ax.transAxes,fontweight='bold',va='bottom')
# Fig1: theory, radius, effective height and gain curves in limiting cases
fig,ax=plt.subplots(2,2,figsize=(7.1,5.25));bs=np.linspace(0,1.5,151)
for i,(p,n,g,eta) in enumerate([(4,8,G,1),(4,12,2*G,1)]):
 a=ax[0,i];am=np.array([aperture(p,n,g,b) for b in bs]);ac=np.array([adiabatic_radius(p,n,g,b) for b in bs]);a.plot(bs,am,color=C['micro'],label=r'$a_\mu$');a.plot(bs,ac,color=C['chi'],ls='--',label=r'$a_\chi$');a.plot(bs,np.minimum(am,ac),color=C['local'],ls=':',label=r'$a_{\rm eff}$');a.axhline(RHO,color='#777777',ls='-.',lw=.8,label=r'$\rho_i$');a.set(xlabel=r'Amplitude ratio $\beta$',ylabel='Normalized radius',title=rf'$(p,n)=({p},{n}),\ g_p/g_{{ref}}={g/G:g}$',ylim=(.7,1.015));a.grid(alpha=.15);panel(a,'ab'[i]);
 if i==0:a.legend(loc='lower left',ncol=2)
 a=ax[1,i];a.plot(bs,1+bs**2,color=C['plain'],label=r'$W(1)$');a.plot(bs,potential(am,p,n,bs),color=C['micro'],label=r'$W(a_\mu)$');a.plot(bs,potential(np.minimum(am,ac),p,n,bs),color=C['local'],label=r'$W(a_{\rm eff})$');a.set(xlabel=r'Amplitude ratio $\beta$',ylabel=r'Effective wall energy / $E_*$');a.grid(alpha=.15);panel(a,'cd'[i]);
 if i==0:a.legend(loc='upper left')
save(fig,'Fig01_effective_radii')
# Fig2 historical cases
r=pd.read_csv(D/'retrospective_combined.csv');fig,axs=plt.subplots(1,3,figsize=(7.1,2.65),sharey=True)
for i,(v,p,n,s,e) in enumerate([('V7',3,4,2,.25),('V6',4,8,1,1.),('V6',4,12,2,1.)]):
 a=axs[i];z=r[(r.version==v)&(r.folder=='scan')&(r.p==p)&(r.n==n)&(r.s==s)&(r.eta==e)].sort_values('b');a.plot(z.b/10,z.rf_pct,'o-',color=C['rf'],markersize=3,label='Full RF');
 for m in ['plain','micro','local']:a.plot(z.b/10,z[f'{m}_quad_pct'],color=C[m],ls={'plain':'--','micro':'-.','local':'-'}[m],label=labels[m]);
 a.set(xlabel=r'$\beta$',title=rf'$({p},{n}),\ g/g_{{ref}}={2**(s-1):g},\ \eta={e:g}$',ylim=(35,103));a.grid(alpha=.15);panel(a,'abc'[i])
axs[0].set_ylabel('Retained fraction (%)');axs[0].legend(loc='lower left',fontsize=6.9);save(fig,'Fig02_historical_mechanisms')
# Fig3 external strong-field prediction scatter
z=pd.read_csv(D/'local_test/diagnostics.csv');fig,axs=plt.subplots(1,3,figsize=(7.1,2.65),sharex=True,sharey=True)
for i,m in enumerate(['plain','micro','local']):
 a=axs[i];lo=z.chi_wall<=CHI;hi=~lo;a.plot([0,100],[0,100],color='#999999',ls='--',lw=1);a.scatter(z.loc[lo,'rf_pct'],z.loc[lo,f'{m}_quad_pct'],s=20,facecolors='none',edgecolors='#0072B2',label=r'$\chi(1)\leq\chi_*$');a.scatter(z.loc[hi,'rf_pct'],z.loc[hi,f'{m}_quad_pct'],s=19,color='#D55E00',alpha=.8,label=r'$\chi(1)>\chi_*$');mae=(z[f'{m}_quad_pct']-z.rf_pct).abs().mean();a.set(title=labels[m]+f'\nMAE = {mae:.2f} pp',xlabel='Full RF retention (%)',xlim=(0,103),ylim=(0,103),aspect='equal');a.grid(alpha=.12);panel(a,'abc'[i])
axs[0].set_ylabel('Predicted retention (%)');axs[0].legend(loc='lower right',fontsize=7);save(fig,'Fig03_external_prediction')
# Fig4 compare error vs gradient and historical/independent bars
fig,axs=plt.subplots(1,2,figsize=(7.1,3.0));bins=[0,.12,.244,.4,.6,1.0,2.0];a=axs[0];r['bin']=pd.cut(r.chi_wall,bins);p=r.groupby('bin',observed=True);x=np.arange(len(p));
for m in ['plain','micro','local']:
 err=p.apply(lambda w:(w[f'{m}_quad_pct']-w.rf_pct).abs().mean(),include_groups=False);a.plot(x,err,'o-',ms=4,color=C[m],label=labels[m]);
a.set_xticks(x,[f'{i.left:g}–{i.right:g}' for i in err.index],rotation=25);a.set(xlabel=r'Maximum gradient $\chi(1)$',ylabel='Mean absolute error (pp)',title='Historical V6–V8 (919 cells)');a.legend(fontsize=7);a.grid(alpha=.15);panel(a,'a')
a=axs[1];modes=['plain','micro','local'];groups=[r,z];width=.23
for i,m in enumerate(modes):
 vals=[(w[f'{m}_quad_pct']-w.rf_pct).abs().mean() for w in groups];bars=a.bar(np.arange(2)+(i-1)*width,vals,width,color=C[m],label=labels[m]);a.bar_label(bars,fmt='%.2f',fontsize=8,padding=2)
a.set_xticks([0,1],['Historical\n919 cells','External\n62 cells']);a.set(ylabel='Mean absolute error (pp)',title='Frozen-parameter validation',ylim=(0,20));a.grid(axis='y',alpha=.15);panel(a,'b');save(fig,'Fig04_error_reduction')
# Fig5 actual boundary control
z=pd.read_csv(D/'boundary/boundary.csv');fig,axs=plt.subplots(1,3,figsize=(7.1,2.7),sharey=True)
for i,((p,n),w) in enumerate(z.groupby(['p','n'],sort=False)):
 a=axs[i];x=np.arange(2);bar=a.bar(x-.17,w.standard_pct,.34,color='#0072B2',label='Physical aperture');a.bar_label(bar,fmt='%.1f',fontsize=8,padding=1);bar=a.bar(x+.17,w.extended_pct,.34,color='#D55E00',label='Extended diagnostic');a.bar_label(bar,fmt='%.1f',fontsize=8,padding=1);a.set_xticks(x,[r'$\beta=0$',rf'$\beta={w.b.iloc[1]/10:g}$']);a.set(title=rf'$({p},{n}),\ a_{{ext}}={w.extended_radius.iloc[0]:.3f}$',ylim=(0,112));a.grid(axis='y',alpha=.15);panel(a,'abc'[i])
axs[0].set_ylabel('RF retention (%)');axs[0].legend(fontsize=7,loc='lower left');save(fig,'Fig05_boundary_intervention')
# Fig6 orbit diagnostics
s=pd.read_csv(D/'boundary/orbits/summary.csv');fig,axs=plt.subplots(2,3,figsize=(7.1,4.4))
for i in range(3):
 t=s[s.regime==i].iloc[0];w=pd.read_csv(D/'boundary/orbits'/t.file);a=axs[0,i];a.plot(w.rf,w.lab_r,color=C['rf'],label='Laboratory radius');a.plot(w.rf,w.inverse_r,color=C['micro'],label='Inverse-map center');a.axhline(1,color='#555555',ls='--',lw=.8);a.axhline(t.effective_a,color=C['local'],ls=':',label=r'$a_\mu$');a.set(title=rf'$({t.p:g},{t.n:g}),\ \beta={t.b:g}$',ylabel='Radius' if i==0 else None);a.grid(alpha=.15);panel(a,'abc'[i]);
 if i==0:a.legend(fontsize=7,loc='lower left')
 a=axs[1,i];a.plot(w.rf,w.H/t.H0,color=C['local'],label=r'$H_{rec}/H_0$');a.axhline(1,color='#999999',ls='--',lw=.8);a.set(xlabel='RF periods',ylabel='Reconstructed energy ratio' if i==0 else None);a.grid(alpha=.15);panel(a,'def'[i]);
 if i==0:a.legend(fontsize=7)
save(fig,'Fig06_orbit_diagnostics')
# Fig7 gains, local model policy does not reliably optimize
p=pd.read_csv(D/'local_test/policy.csv');fig,ax=plt.subplots(figsize=(7.1,3.35));x=np.arange(len(p));w=.26
for i,(key,label,col) in enumerate([('old','Global gradient rule','#909090'),('micro','Micromotion + global cap','#0072B2'),('local','Local-radius optimization','#D55E00')]):
 y=p[f'{key}_gain_pp'];low=y-p[f'{key}_gain_lo'];high=p[f'{key}_gain_hi']-y;ax.bar(x+(i-1)*w,y,w,label=label,color=col,yerr=[low,high],error_kw={'elinewidth':.7,'capsize':1.5})
ax.axhline(0,color='#444444',lw=.9);ax.set_xticks(x,[f'{a.p:g},{a.n:g}\n{a.scale:g}; {a.eta:g}' for a in p.itertuples()]);ax.set(xlabel=r'$(p,n)$; coupling multiplier; $\eta$',ylabel='Gain relative to pure mode (pp)');ax.legend(ncol=3,loc='upper left',fontsize=7);ax.grid(axis='y',alpha=.15);save(fig,'Fig07_policy_limits')
