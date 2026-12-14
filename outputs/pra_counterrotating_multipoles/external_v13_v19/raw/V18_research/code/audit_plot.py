import json, numpy as np,pandas as pd,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path
P=Path(__file__).resolve().parents[1]; D=P/'data'; S=P/'provenance'; F=P/'figures';F.mkdir(exist_ok=True)
x=pd.read_csv(D/'individual.csv'); checks={}
for ds,f in [('calibration','v10_original_predictions.csv'),('same_field_holdout','v10_original_holdout_predictions.csv')]:
 a=x[x.dataset==ds].merge(pd.read_csv(S/f),left_on=['field','start'],right_on=['case','id'],validate='one_to_one');n=int((a.V10!=a.Mfull).sum());r=int((a.RF_x!=a.RF_y).sum());assert len(a)==len(x[x.dataset==ds]) and n==r==0;checks[ds]={'pairs':len(a),'prediction_disagreements':n,'RF_disagreements':r}
c=pd.read_csv(D/'numerical_control.csv');m=pd.read_csv(D/'metrics.csv'); a=pd.read_csv(D/'per_field.csv'); audit=dict(baseline_reconstruction=checks,new_trajectories_with_step_controls=int(2*12*128),new_fields=12,new_starts_per_field=128,horizon_RF=5000,unresolved=0,max_step_delta_pp=float(c.delta_pp.abs().max()),max_individual_step_disagreement_pp=float(c.disagreement_pp.max()),late_losses_1000_to_5000=int(c.late_losses.sum()),metrics=m.to_dict(orient='records'));(P/'audit.json').write_text(json.dumps(audit,indent=2))
plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':160})
sets=['calibration','same_field_holdout','new_fields_1000','new_fields_5000','v17_radial_5000']; labels=['Calibration\n80 fields','New starts\n80 fields','New fields\n1000 RF','New fields\n5000 RF','V17 archival\n5000 RF'];pos=np.arange(len(sets));fig,ax=plt.subplots(figsize=(8,4.6),layout='constrained');
for j,(name,lab) in enumerate([('V10','V10'),('best','V18')]):
 y=[m[(m.dataset==s)&(m.model==name)].MAE.iloc[0] for s in sets];ax.bar(pos+(j-.5)*.33,y,width=.33,label=lab);ax.bar_label(ax.containers[-1],fmt='%.2f',fontsize=8)
ax.set_xticks(pos,labels);ax.set_ylabel('MAE (percentage points)');ax.legend();ax.set_ylim(0,25)
for ext in ('png','pdf'):fig.savefig(F/f'01_MAE.{ext}');plt.close(fig)
fig,ax=plt.subplots(figsize=(5.2,5.1),layout='constrained');b=a[a.dataset=='new_fields_5000'];
for name,lab,marker in [('V10','V10','o'),('best','V18','s')]:
 k=b[b.model==name];ax.scatter(k.rf,k.pred,label=lab,marker=marker,alpha=.8)
ax.plot([0,100],[0,100],'--',color='gray',lw=1);ax.set(xlim=(15,90),ylim=(15,90),xlabel='Full RF retention (%)',ylabel='Predicted retention (%)');ax.legend()
for ext in ('png','pdf'):fig.savefig(F/f'02_parity.{ext}');plt.close(fig)
fig,ax=plt.subplots(figsize=(8,4.5),layout='constrained');v=b[b.model=='V10'].sort_values('id');w=b[b.model=='best'].sort_values('id');pos=np.arange(len(v));ax.bar(pos-.17,v.error,width=.34,label='V10');ax.bar(pos+.17,w.error,width=.34,label='V18');ax.set_xticks(pos,v.id,rotation=0);ax.axhline(0,color='gray',lw=1);ax.set(xlabel='New field ID',ylabel='Signed error (percentage points)');ax.legend()
for ext in ('png','pdf'):fig.savefig(F/f'03_field_errors.{ext}');plt.close(fig)
