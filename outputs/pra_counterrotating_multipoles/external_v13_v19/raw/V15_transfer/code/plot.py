from pathlib import Path
import pandas as pd,numpy as np,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
D=Path(__file__).resolve().parents[1]/'data';F=D.parent/'figures';F.mkdir(exist_ok=True)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.spines.top':False,'axes.spines.right':False,'axes.labelsize':10,'xtick.labelsize':8,'ytick.labelsize':8,'legend.fontsize':8,'pdf.fonttype':42,'svg.fonttype':'none','savefig.bbox':'tight'})
colors={'importance':'#0072B2','age_memory_rad4_launch4':'#009E73','age_rad4':'#D55E00','stationary_rad8':'#8F8F8F','initial_bins_2d_8':'#CC79A7'}
label={'importance':'Survival reweighting','age_memory_rad4_launch4':'Age + launch memory','age_rad4':'Age only','stationary_rad8':'Stationary projection','initial_bins_2d_8':'Launch survival bins'}
p=pd.read_csv(D/'predictions.csv'); direct=pd.read_csv(D/'direct_predictions.csv'); mem=pd.read_csv(D/'direct_memory_predictions.csv'); dm=pd.concat([direct,mem],ignore_index=True); order=['(2,7)','(2,8)','(2,9)','Rotating 6','FEM R','FEM S','Mixed','Standing 2']
def save(fig,name):
 for ext in ['png','pdf','svg']:fig.savefig(F/f'{name}.{ext}',dpi=220)
 plt.close(fig)
fig,axs=plt.subplots(2,4,figsize=(10.8,5.1),sharex=True,sharey=True,layout='constrained')
for ax,field in zip(axs.ravel(),order):
 q=p[(p.field==field)&(p.distribution=='uniform')];t=q[q.method=='importance'];ax.plot(t.rf,100*t.truth,'k-',marker='o',ms=2.5,lw=1.6,label='RF reference')
 for m in ['stationary_rad8','age_rad4','age_memory_rad4_launch4','importance']:
  z=q[q.method==m];ax.plot(z.rf,100*z.prediction,color=colors[m],ls={'stationary_rad8':'--','age_rad4':':','age_memory_rad4_launch4':'-.','importance':'-'}[m],lw=1.35,label=label[m]);
 ax.set_title(field);ax.set_xscale('symlog',linthresh=1);ax.set_xticks([0,1,10,100,1000]);ax.set_xticklabels(['0','1','10','100','1000']);ax.set_ylim(-2,102);ax.grid(alpha=.16);ax.set_yticks([0,25,50,75,100])
for ax in axs[:,0]:ax.set_ylabel('Survival (%)')
for ax in axs[-1]:ax.set_xlabel('RF periods')
h,l=axs[0,0].get_legend_handles_labels();fig.legend(h,l,loc='outside upper center',ncols=3,frameon=False);save(fig,'Fig01_survival_curves')
fig,axs=plt.subplots(1,2,figsize=(9,4.2),layout='constrained',sharey=True)
for ax,df,ttl in [(axs[0],p,'(a) Reweighted independent ensemble'),(axs[1],dm,'(b) Directly sampled new distributions')]:
 q=df[df.rf==1000];ax.plot([0,100],[0,100],color='.65',ls='--',lw=1)
 for m in ['initial_bins_2d_8','age_memory_rad4_launch4','importance']:
  z=q[q.method==m];ax.scatter(100*z.truth,100*z.prediction,s=22,alpha=.72,marker={'initial_bins_2d_8':'^','age_memory_rad4_launch4':'s','importance':'o'}[m],color=colors[m],label=label[m]);
 ax.set(xlim=(-2,102),ylim=(-2,102),title=ttl,xlabel='RF survival (%)');ax.set_aspect('equal');ax.grid(alpha=.15)
axs[0].set_ylabel('Predicted survival (%)');axs[1].legend(loc='lower right',frameon=False);save(fig,'Fig02_prediction_parity')
fig,axs=plt.subplots(1,2,figsize=(10.1,4.4),layout='constrained')
for ax,df,title,ms in [(axs[0],p,'(a) 48 reweighted tests',['stationary_rad8','age_rad4','age_memory_rad4_launch4','initial_bins_2d_8','importance']),(axs[1],dm,'(b) 24 directly sampled tests',['unweighted_baseline','age_memory_rad4_launch4','initial_bins_2d_8','importance'])]:
 z=df[df.rf==1000].copy();z['error']=100*abs(z.prediction-z.truth);v=[z[z.method==m].error.mean() for m in ms];y=np.arange(len(ms));ax.barh(y,v,color=[colors.get(m,'.6') for m in ms],height=.62);ax.set_yticks(y,[label.get(m,'Unweighted baseline') for m in ms]);ax.invert_yaxis();ax.set_xlabel('Mean absolute error (percentage points)');ax.set_title(title);ax.grid(axis='x',alpha=.15);ax.set_xlim(0,max(v)*1.23)
 for yy,val in zip(y,v):ax.text(val+max(v)*.023,yy,f'{val:.2f}',va='center')
save(fig,'Fig03_error_comparison')
fig,axs=plt.subplots(1,3,figsize=(10.4,4.1),layout='constrained',sharey=True)
for ax,dist in zip(axs,['cold','outer_hot','hard_ring']):
 q=dm[(dm.rf==1000)&(dm.distribution==dist)];v=q[q.method=='importance'].set_index('field').loc[order];m=q[q.method=='age_memory_rad4_launch4'].set_index('field').loc[order];y=np.arange(len(order));ax.scatter(100*v.truth,y,marker='o',s=30,c='k',label='RF');ax.scatter(100*v.prediction,y,marker='x',s=45,c=colors['importance'],label='Reweighting');ax.errorbar(100*m.prediction,y,xerr=[np.zeros(len(y)),100*m.unknown],fmt='s',mfc='none',mec=colors['age_memory_rad4_launch4'],ecolor=colors['age_memory_rad4_launch4'],ms=5,capsize=2,label='Memory operator');ax.set_title(dist.replace('_',' '));ax.set_xlabel('Survival at 1000 RF (%)');ax.set_xlim(-2,102);ax.grid(axis='x',alpha=.18);ax.set_yticks(y,order)
axs[0].invert_yaxis();axs[2].legend(loc='lower right',frameon=False);save(fig,'Fig04_direct_distribution_tests')
