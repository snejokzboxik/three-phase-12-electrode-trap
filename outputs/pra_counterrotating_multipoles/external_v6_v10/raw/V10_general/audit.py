import json,pandas as pd,numpy as np
from pathlib import Path
P=Path(__file__).parent
blocks=[('rf64',106,256),('rf128',106,256),('holdout128',106,512),('holdout_dop32',15,512),('mixed_external/rf64',24,512),('mixed_external/rf128',24,512)]
counts={};errors=0
for folder,m,n in blocks:
 files=list((P/folder).glob('*.csv'));assert len(files)==m,(folder,len(files));count=0
 for p in files:
  a=pd.read_csv(p);assert len(a)==n and np.array_equal(a.id,np.arange(n));assert a.status.isin([0,1,2,3]).all();assert (a.exit_rf>=0).all() and (a.exit_rf<=1000).all();assert (a.loc[a.status==1,'exit_rf']==1000).all();assert (a.loc[a.status==2,'exit_rf']==0).all();errors+=int((a.status==3).sum());count+=len(a)
 counts[folder]=count
assert sum(counts.values())==140800 and errors==0
slowcounts={}
for folder,m,n in [('slow16',26,256),('slow32',26,256),('holdout_slow32',26,512),('mixed_external/slow16',24,512),('mixed_external/slow32',24,512)]:
 files=list((P/folder).glob('*.csv'));assert len(files)==m;count=0
 for p in files:
  a=pd.read_csv(p);assert len(a)==n and np.array_equal(a.id,np.arange(n));assert a[['slow0','slowmu','slowfull','lab','labchi']].isin([0,1]).all().all();assert (a.slowfull<=a.slowmu).all() and (a.slowmu<=a.slow0).all();count+=len(a)
 slowcounts[folder]=count
assert sum(slowcounts.values())==51200
f=pd.read_csv(P/'final_summary.csv');m=pd.read_csv(P/'mixed_external/slow_summary.csv');assert len(f)==106 and len(m)==24
for r in f.itertuples():
 a=pd.read_csv(P/f'holdout128/{r.id}.csv');assert abs(100*(a.status==1).mean()-r.rf128)<1e-10
for r in m.itertuples():
 a=pd.read_csv(P/f'mixed_external/rf128/{r.id}.csv');assert abs(100*(a.status==1).mean()-r.rf)<1e-10
err=np.r_[f.hybrid_err,m.slowfull_err];res={'passed':True,'RF_records':counts,'RF_total':sum(counts.values()),'numerical_error_status':errors,'slow_records':slowcounts,'slow_total':sum(slowcounts.values()),'configurations':130,'final_holdout_cases':130,'MAE_pp':float(abs(err).mean()),'worst_abs_error_pp':float(abs(err).max()),'within_2pp':int(sum(abs(err)<=2)),'within_5pp':int(sum(abs(err)<=5)),'note':'Audit checks completeness and internal arithmetic, not physical accuracy or scientific priority.'};(P/'audit.json').write_text(json.dumps(res,indent=2));print(json.dumps(res,indent=2))
