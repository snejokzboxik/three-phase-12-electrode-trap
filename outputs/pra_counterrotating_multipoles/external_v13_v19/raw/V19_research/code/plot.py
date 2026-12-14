import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt,numpy as np,pandas as pd
from pathlib import Path
P=Path(__file__).resolve().parents[1];D=P/'data';F=P/'figures';f=pd.read_csv(D/'dynamic_per_field.csv');
sets=[('Original 130',f[f.dataset.isin(['v10_holdout','mixed_external'])]),('Central 80',f[(f.dataset=='v10_holdout')&(f.branch=='radial')]),('Noncentral 50',f[f.dataset.isin(['v10_holdout','mixed_external'])&(f.branch=='slow_dynamics')]),('FEM 6',f[(f.dataset=='v10_holdout')&(f.category=='FEM_h50_sym')]),('New mixed 8',f[f.dataset=='new_mixed']),('New leading 8',f[f.dataset=='new_leading']),('New 16',f[f.dataset.str.startswith('new_')])];x=np.arange(len(sets));fig,ax=plt.subplots(figsize=(10,4.6),layout='constrained')
for j,model in enumerate(['V10','V19']):ax.bar(x+(j-.5)*.36,[q[q.model==model].error.abs().mean() for _,q in sets],width=.36,label=model)
ax.set_xticks(x,[n for n,_ in sets],rotation=25,ha='right');ax.set_ylabel('MAE (percentage points)');ax.legend();fig.savefig(F/'mae.png',dpi=180);plt.close(fig)
q=f[(f.dataset=='v17_long')&f.field.isin([102,103,147])];fig,ax=plt.subplots(figsize=(7,4.2),layout='constrained');x=np.arange(3);ids=[102,103,147];ax.bar(x-.25,[q[(q.field==i)&(q.model=='V10')].RF.iloc[0] for i in ids],.25,label='RF');
for j,m in enumerate(['V10','V19']):ax.bar(x+j*.25,[q[(q.field==i)&(q.model==m)].pred.iloc[0] for i in ids],.25,label=m)
ax.set_xticks(x,['FEM rotating','FEM standing','Mixed spectrum']);ax.set_ylabel('Survival at 5000 RF (%)');ax.legend();fig.savefig(F/'fem_5000.png',dpi=180);plt.close(fig)
q=f[f.dataset.str.startswith('new_')];fig,ax=plt.subplots(figsize=(6,5),layout='constrained');
for m in ['V10','V19']:
 d=q[q.model==m];ax.scatter(d.RF,d.pred,label=m,alpha=.7)
ax.plot([0,40],[0,40],'k--',linewidth=1);ax.set(xlabel='RF survival (%)',ylabel='Prediction (%)');ax.legend();fig.savefig(F/'new_fields_parity.png',dpi=180);plt.close(fig)
