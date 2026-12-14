import json, numpy as np,pandas as pd
from pathlib import Path
from fit import *
P=Path(__file__).resolve().parents[1]; D=P/'data'; S=P/'provenance'; cfgs=json.loads((D/'frozen_models.json').read_text()); allrows=[];summary=[]
sets={'calibration':read_data(S/'v10_protocol.json',S/'v10_starts.txt',S/'v10_rf128',set(range(80))),'same_field_holdout':read_data(S/'v10_protocol.json',S/'v10_holdout.txt',S/'v10_holdout128',set(range(80))),'new_fields_1000':read_data(D/'new_protocol.json',D/'new_starts.txt',D/'new256',horizon=1000),'new_fields_5000':read_data(D/'new_protocol.json',D/'new_starts.txt',D/'new256'),'v17_radial_5000':read_data(S/'v17_radial_protocol.json',S/'v17_starts.txt',S/'v17_rf256',horizon=5000)}
for dataset,data in sets.items():
 for name,cfg in cfgs.items():
  a=metrics(data,cfg);a['dataset']=dataset;a['model']=name;allrows.append(a);summary.append(dict(dataset=dataset,model=name,n_fields=len(a),n_starts=sum(len(y) for r,y,x,b in data),MAE=a.error.abs().mean(),bias=a.error.mean(),max_abs=a.error.abs().max(),accuracy=a.acc.mean(),false_protected=a.false_protected.mean(),false_unprotected=a.false_unprotected.mean()))
a=pd.concat(allrows);a.to_csv(D/'per_field.csv',index=False); s=pd.DataFrame(summary);s.to_csv(D/'metrics.csv',index=False);print(s.pivot(index='model',columns='dataset',values='MAE').round(3).to_string());print(s[s.dataset=='new_fields_5000'].to_string(index=False)); print(a[(a.dataset=='new_fields_5000') & (a.model.isin(['V10','best']))].pivot(index='id',columns='model',values='error').round(3))
# individual predictions and controls
ind=[]
for dataset,data in sets.items():
 for r,y,a,b in data:
  for i,t in enumerate(y):
   row={'dataset':dataset,'field':r['id'],'start':i,'RF':int(t)}
   for name,cfg in cfgs.items():row[name]=int(prediction(b if cfg['correct'] else a,cfg['variant'],cfg['theta'],cfg['lam'])[i])
   ind.append(row)
pd.DataFrame(ind).to_csv(D/'individual.csv',index=False)
cc=[]
for r,y,a,b in sets['new_fields_5000']:
 i=r['id'];p=pd.read_csv(D/f'new128/{i}.csv');q=pd.read_csv(D/f'new256/{i}.csv');assert len(p)==len(q)==128 and (p.status!=3).all();v=p.status==1;w=q.status==1;cc.append(dict(id=i,rf128=100*v.mean(),rf256=100*w.mean(),delta_pp=100*(w.mean()-v.mean()),disagreement_pp=100*(w!=v).mean(),late_losses=int(((q.status==0)&(q.exit_rf>1000)).sum())))
pd.DataFrame(cc).to_csv(D/'numerical_control.csv',index=False)
# paired field bootstrap, descriptive only; configurations intentionally designed, not random population
rng=np.random.default_rng(180621); boot=[]
for dataset in sets:
 x=a if False else pd.concat(allrows); v=x[(x.dataset==dataset)&(x.model=='V10')].sort_values('id').error.abs().to_numpy(); w=x[(x.dataset==dataset)&(x.model=='best')].sort_values('id').error.abs().to_numpy();d=v-w;z=d[rng.integers(len(d),size=(10000,len(d)))].mean(axis=1);boot.append(dict(dataset=dataset,MAE_gain=d.mean(),bootstrap_low=np.quantile(z,.025),bootstrap_high=np.quantile(z,.975),improved=int((d>0).sum()),worse=int((d<0).sum()),tie=int((d==0).sum())))
pd.DataFrame(boot).to_csv(D/'paired_differences.csv',index=False)
