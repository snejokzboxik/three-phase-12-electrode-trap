from pathlib import Path
import pandas as pd,numpy as np
from model import *
D=Path(__file__).resolve().parents[1]/'data';P=D.parent/'provenance'
meta=pd.read_csv(P/'retrospective_manifest.csv');npz=np.load(P/'retrospective_labels.npz');a=pd.read_csv(D/'retrospective.csv');assert len(meta)==len(a)
rows=[]
for i,r in enumerate(meta.itertuples()):
 p,n,g,b,eta=r.p,r.n,G*r.scale,r.b/10,r.eta;st=npz[r.starts_key];ok=npz[r.key]==1;amu=aperture(p,n,g,b);ac=adiabatic_radius(p,n,g,b);acomb=min(amu,ac);pr=classify_at(st,acomb,p,n,b)
 d=dict(a_mu=amu,a_chi=ac,a_combined=acomb,chi_wall=g*(p-1+b*(n-1)),local_quad_pct=100*measure_at(acomb,p,n,b,eta),local_sample_pct=100*pr.mean(),local_false_safe=int((pr&~ok).sum()),local_false_loss=int((~pr&ok).sum()),local_accuracy_pct=100*(pr==ok).mean());rows.append(d)
a=pd.concat([a,pd.DataFrame(rows)],axis=1);a.to_csv(D/'retrospective_combined.csv',index=False)
metrics=[]
for label,z in [('all',a),('above_chi',a[a.chi_wall>CHI]),('below_chi',a[a.chi_wall<=CHI])]+[(f'{v}_{f}',z) for (v,f),z in a.groupby(['version','folder'])]:
 for m in ['plain','micro','local']:
  metrics.append(dict(group=label,model=m,cells=len(z),mae_quad_pp=(z[f'{m}_quad_pct']-z.rf_pct).abs().mean(),bias_pp=(z[f'{m}_quad_pct']-z.rf_pct).mean(),mae_sample_pp=(z[f'{m}_sample_pct']-z.rf_pct).abs().mean(),accuracy_pct=z[f'{m}_accuracy_pct'].mean(),false_safe=z[f'{m}_false_safe'].sum(),false_loss=z[f'{m}_false_loss'].sum()))
pd.DataFrame(metrics).to_csv(D/'retrospective_combined_metrics.csv',index=False);print(pd.DataFrame(metrics).to_string(index=False))
