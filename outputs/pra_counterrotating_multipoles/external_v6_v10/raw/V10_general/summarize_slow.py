import pathlib,pandas as pd,numpy as np
P=pathlib.Path(__file__).parent
for folder,src,rf,lo,hi,out in [(P,'summary.csv','rf128','slow16','slow32','slow_summary.csv'),(P,'holdout_summary.csv','holdout128',None,'holdout_slow32','holdout_slow_summary.csv'),(P/'mixed_external','summary.csv','rf128','slow16','slow32','slow_summary.csv')]:
 f=pd.read_csv(folder/src);rows=[]
 for _,r in f[f.id>=80].iterrows():
  i=r.id;b=pd.read_csv(folder/f'{hi}/{i}.csv'); y=pd.read_csv(folder/f'{rf}/{i}.csv').status==1;d={'id':i,'label':r.label,'category':r.category,'rf':100*y.mean()}
  a=pd.read_csv(folder/f'{lo}/{i}.csv') if lo else None
  for k in ['slow0','slowmu','slowfull','lab','labchi']:
   d[k]=100*b[k].mean();d[k+'_err']=d[k]-d['rf'];d[k+'_acc']=100*np.mean(b[k]==y);d[k+'_false_protected']=100*np.mean((b[k]==1)&~y);d[k+'_false_unprotected']=100*np.mean((b[k]==0)&y)
   if a is not None:d[k+'_conv_pp']=100*abs(b[k].mean()-a[k].mean());d[k+'_conv_fate']=100*np.mean(a[k]!=b[k])
  d['energy_max']=b.max_energy_rel.max();rows.append(d)
 f=pd.DataFrame(rows);f.to_csv(folder/out,index=False)
 print(folder.name,out,len(f),f.filter(regex='_err$').abs().mean().round(3).to_dict(),'max',f.slowfull_err.abs().max())
f=pd.read_csv(P/'holdout_summary.csv');s=pd.read_csv(P/'holdout_slow_summary.csv');x=f.merge(s[['id','slowfull','slowfull_err','slowfull_acc']],on='id',how='left');x['hybrid']=x.slowfull.fillna(x.Mfull);x['hybrid_err']=x.hybrid-x.rf128;x['hybrid_acc']=x.slowfull_acc.fillna(x.Mfull_acc);x.to_csv(P/'final_summary.csv',index=False)
