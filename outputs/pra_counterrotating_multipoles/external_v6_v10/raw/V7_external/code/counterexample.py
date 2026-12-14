from pathlib import Path
import pandas as pd,numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
D=Path(__file__).resolve().parents[1]/'data';F=D.parent/'figures';a=pd.read_csv(D/'scan_summary.csv');c=pd.read_csv(D/'confirm_results.csv');a=a[(a.p==3)&(a.n==4)&(a.scale==2)];c=c[(c.p==3)&(c.n==4)&(c.scale==2)].sort_values('eta')
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'svg.fonttype':'none','savefig.dpi':240})
fig,axs=plt.subplots(1,2,figsize=(8,3.8),layout='constrained');colors=['#D55E00','#0072B2']
for j,e in enumerate([.25,2.]):
 z=a[a.eta==e];x=z.beta.to_numpy();ax=axs[0];ax.plot(x,z.gain_pp,marker='o',ms=3,color=colors[j],label=f'η={e:g}, full RF');ax.fill_between(x,z.gain_lo.to_numpy(),z.gain_hi.to_numpy(),alpha=.12,color=colors[j]);ax.plot(x,z.gain_protected_pp,ls='--',color=colors[j],lw=1.2,label=f'η={e:g}, averaged');
axs[0].axhline(0,color='.45',lw=.8);axs[0].axvline(1.3,color='.45',lw=.9,ls=':');axs[0].set(xlabel='Field ratio β',ylabel='Retention / protected gain (pp)',title='(a) Same field, different injection');axs[0].legend(frameon=False,fontsize=8);axs[0].grid(axis='y',color='.92')
ax=axs[1];y=c.gain_pred_pp.to_numpy();ax.bar([0,1],y,color=colors,width=.52);ax.errorbar([0,1],y,yerr=[y-c.gain_pred_lo.to_numpy(),c.gain_pred_hi.to_numpy()-y],fmt='none',ecolor='black',capsize=3,lw=1);ax.axhline(0,color='.45',lw=.8);ax.set_xticks([0,1],['η = 0.25','η = 2']);ax.set_ylabel('RF retention gain (pp)');ax.set_title('(b) Independent 1024-start test',loc='left');ax.set_ylim(-9,37);ax.grid(axis='y',color='.93');ax.text(0,-8,f'{y[0]:+.2f}',ha='center',va='center',color=colors[0]);ax.text(1,33.3,f'{y[1]:+.2f}',ha='center',va='center',color=colors[1]);fig.suptitle(r'$(p,n)=(3,4),\ g_p=2g_{ref},\ \beta_{pred}=1.3,\ \chi_{max}=0.243935$')
for ext in ['pdf','svg','png']:fig.savefig(F/f'Fig06_energy_counterexample.{ext}',bbox_inches='tight',pad_inches=.08)
