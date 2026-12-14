from pathlib import Path
import pandas as pd,numpy as np,matplotlib.pyplot as plt
r=Path(__file__).resolve().parents[1]; d=r/'data'; f=r/'figures';f.mkdir(exist_ok=True)
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'savefig.dpi':240})
a=pd.read_csv(d/'focus_comparison.csv');b=a[(a.method=='unified')&(a.steps==16)].set_index('id').loc[[3,131,5,78,102,103,147,167]]
x=np.arange(len(b)); fig,ax=plt.subplots(figsize=(8,3.8));w=.24
ax.bar(x-w,b.rf,w,label='RF reference (128 steps)');ax.bar(x,b.O4,w,label='V11 O4');ax.bar(x+w,b.retention,w,label='V12 full-flow split (16 steps)');ax.set_ylabel('Retention at 1000 RF (%)');ax.set_xticks(x,['(2,7)','(2,8)','(2,9)','p=6 rot.','FEM R','FEM S','Mixed','p=2 stand.'],rotation=15);ax.legend(loc='upper center',bbox_to_anchor=(.5,1.18),ncol=3,fontsize=8,frameon=False);ax.set_ylim(0,100);fig.tight_layout()
for ext in ['png','svg']:fig.savefig(f/f'Fig01_focus.{ext}',bbox_inches='tight');plt.close(fig) if ext=='svg' else None
fig,ax=plt.subplots(figsize=(5.4,3.8))
for m,g in a.groupby('method'):
 v=g.groupby('steps').error.mean();ax.plot(v.index,v.values,'o-',label=m)
ax.set(xscale='log',yscale='log',xlabel='Steps per RF period',ylabel='Mean absolute difference (pp)');ax.set_xticks([2,4,8,16,32,64,128],[2,4,8,16,32,64,128]);ax.legend(frameon=False);fig.tight_layout()
for ext in ['png','svg']:fig.savefig(f/f'Fig02_resolution.{ext}',bbox_inches='tight');plt.close(fig) if ext=='svg' else None
b=pd.read_csv(d/'main_summary.csv');fig,ax=plt.subplots(figsize=(4.8,4.5));ax.plot([0,100],[0,100],'--',linewidth=.9)
for m,g in b.groupby('group'):ax.scatter(g.rf_reference,g.unified,s=18,alpha=.7,label=m)
ax.set(xlabel='Archived RF retention (%)',ylabel='V12 retention (%)',xlim=(-2,102),ylim=(-2,102),aspect='equal');ax.legend(frameon=False);fig.tight_layout()
for ext in ['png','svg']:fig.savefig(f/f'Fig03_parity.{ext}',bbox_inches='tight');plt.close(fig) if ext=='svg' else None
