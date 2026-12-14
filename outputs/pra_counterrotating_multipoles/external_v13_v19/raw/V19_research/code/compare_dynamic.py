import pandas as pd,numpy as np
from pathlib import Path
P=Path(__file__).resolve().parents[1];D=P/'data';H=P/'provenance'
f=pd.read_csv(D/'individual.csv');meta=pd.read_csv(D/'per_field.csv').query("model == 'V10'").set_index(['dataset','field']);rec=[];ind=[]
for (ds,i),a in f.groupby(['dataset','field']):
 m=meta.loc[ds,i];y=a.RF.to_numpy(bool);T=m.T if False else m['T'];control={};baseline=None
 if m.radial:
  old=a.V10.to_numpy(bool);new=a.V19.to_numpy(bool);kind='radial'
 else:
  p=D/'slow'/ds;kind='slow_dynamics'
  if ds=='v10':baseline=H/'v10'/'slow32'/f'{i}.csv'
  elif ds=='v10_holdout':baseline=H/'v10'/'holdout_slow32'/f'{i}.csv'
  elif ds=='mixed_external':baseline=H/'mixed_external'/'slow32'/f'{i}.csv'
  else:baseline=p/'m0_32'/f'{i}.csv'
  b=pd.read_csv(baseline);old=b['slowfull' if 'slowfull' in b else 'retained'].to_numpy(bool);new=pd.read_csv(p/'m1_32'/f'{i}.csv').retained.to_numpy(bool)
  for tag in ['m1_16','m1_32grid201','m0_16']:
   path=p/tag/f'{i}.csv'
   if path.exists():
    z=pd.read_csv(path).retained.to_numpy(bool);ref=old if tag.startswith('m0') else new;control[tag+'_disagree']=100*np.mean(ref!=z);control[tag+'_delta']=100*abs(ref.mean()-z.mean())
 assert len(old)==len(new)==len(y)
 for model,x in [('V10',old),('V19',new)]:rec.append(dict(dataset=ds,field=i,category=m.category,branch=kind,T=T,n=len(y),model=model,RF=100*y.mean(),pred=100*x.mean(),error=100*(x.mean()-y.mean()),accuracy=100*np.mean(x==y),false_protected=100*np.mean(x&~y),false_unprotected=100*np.mean(~x&y),RF_step_disagree=m.step_disagreement,**control))
 for k in range(len(y)):ind.append([ds,i,k,T,int(y[k]),int(old[k]),int(new[k])])
g=pd.DataFrame(rec);g.to_csv(D/'dynamic_per_field.csv',index=False);pd.DataFrame(ind,columns=['dataset','field','start','T','RF','V10','V19']).to_csv(D/'dynamic_individual.csv',index=False)
g['abs_err']=abs(g.error);metrics=g.groupby(['dataset','branch','model']).agg(fields=('field','size'),MAE=('abs_err','mean'),accuracy=('accuracy','mean'),bias=('error','mean'),false_protected=('false_protected','mean'),false_unprotected=('false_unprotected','mean')).reset_index();metrics.to_csv(D/'dynamic_metrics.csv',index=False);print(metrics.to_string(index=False));print(g[(g.category=='FEM_h50_sym')|((g.dataset=='v17_long')&(g.branch=='slow_dynamics'))].to_string(index=False))
