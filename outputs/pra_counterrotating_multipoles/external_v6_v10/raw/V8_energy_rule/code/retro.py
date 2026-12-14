from pathlib import Path
import numpy as np,pandas as pd
from scipy.stats import t
R=Path(__file__).resolve().parents[1]; D=R/'data';a=pd.read_csv(R/'provenance/confirm_results.csv');out=[]
def ci(x):
 z=100*x.reshape(8,128).mean(1);m=z.mean();h=t.ppf(.975,7)*z.std(ddof=1)/np.sqrt(8);return m,m-h,m+h
def get(path):
 a=pd.read_csv(path);assert len(a)==1024 and np.array_equal(a.id,np.arange(1024)) and a.status.isin([0,1,2]).all();return (a.status.to_numpy()==1).astype(int)
for r in a[a.eta==.25].itertuples():
 p,n,s=int(r.p),int(r.n),[.5,1,2].index(r.scale);b=round(r.beta_pred*10);base=get(R/'provenance/v7_raw'/f'{p}_{8 if p==5 else n}_{s}_0.csv');old=get(R/'provenance/v7_raw'/f'{p}_{n}_{s}_{b}.csv');new=get(D/'v7_retro128'/f'{p}_{n}_{s}_3.csv') if p==3 else base
 d=dict(p=p,n=n,scale=r.scale,eta=.25,old_beta=b/10,new_beta=.3 if p==3 else 0,base_pct=100*base.mean(),old_pct=100*old.mean(),new_pct=100*new.mean());
 for name,x in [('old_gain',old-base),('new_gain',new-base),('new_minus_old',new-old)]:
  d[name+'_pp'],d[name+'_lo'],d[name+'_hi']=ci(x)
 out.append(d)
a=pd.DataFrame(out);a.to_csv(D/'v7_retrospective.csv',index=False);print(a.to_string(index=False));print(a[['old_gain_pp','new_gain_pp','new_minus_old_pp']].mean())
