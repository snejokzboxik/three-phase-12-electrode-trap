import json, numpy as np,pandas as pd
from pathlib import Path
from general import predict,MODELS,radial
from concurrent.futures import ProcessPoolExecutor
P=Path(__file__).resolve().parents[1];D=P/'data';H=P/'provenance';tasks=[]
for ds,folder,protocol,starts,rf,coarse,T in [('v10',H/'v10','protocol.json','starts.txt','rf128','rf64',1000),('v10_holdout',H/'v10','protocol.json','starts_holdout.txt','holdout128',None,1000),('mixed_external',H/'mixed_external','protocol.json','starts.txt','rf128','rf64',1000),('v17_long',H/'v17','protocol.json','starts.txt','rf256','rf128',5000),('new_mixed',D,'new_protocol.json','new_starts.txt','new256','new128',5000),('new_leading',D,'leading_protocol.json','new_starts.txt','leading256','leading128',5000)]:
 for r in json.loads((folder/protocol).read_text())['rows']:
  tasks.append((ds,r,folder,starts,rf,coarse,T))
def work(task):
 ds,r,folder,starts,rf,coarse,T=task;s=np.loadtxt(folder/starts);p=predict(r,s,401);p2=predict(r,s,201);i=r['id'];return task,p,p2
if __name__=='__main__':
 with ProcessPoolExecutor(max_workers=4) as pool:preds=list(pool.map(work,tasks))
 rec=[];ind=[]
 for (ds,r,folder,starts,rf,coarse,T),p,p2 in preds:
  i=r['id'];file=folder/rf/f'{i}.csv'
  if not file.exists():continue
  a=pd.read_csv(file);y=((a.status==1)|(a.exit_rf>T)).to_numpy();assert len(y)==p.shape[1] and not (a.status==3).any();diff=np.nan
  if coarse and (folder/coarse/f'{i}.csv').exists():
   b=pd.read_csv(folder/coarse/f'{i}.csv');yb=((b.status==1)|(b.exit_rf>T)).to_numpy();assert not (b.status==3).any();diff=np.mean(y!=yb)*100
  for j,m in enumerate(MODELS):
   x=p[j];rec.append(dict(dataset=ds,field=i,category=r['category'],radial=radial(r),T=T,n=len(y),model=m,RF=100*y.mean(),pred=100*x.mean(),error=100*(x.mean()-y.mean()),accuracy=100*np.mean(x==y),false_protected=100*np.mean(x&~y),false_unprotected=100*np.mean(~x&y),grid_delta=100*abs(x.mean()-p2[j].mean()),step_disagreement=diff));
  for k in range(len(y)):ind.append([ds,i,k,T,int(y[k]),*[int(x[k]) for x in p],*[int(x[k]) for x in p2]])
 f=pd.DataFrame(rec);f.to_csv(D/'per_field.csv',index=False);pd.DataFrame(ind,columns=['dataset','field','start','T','RF',*MODELS,*[m+'_201' for m in MODELS]]).to_csv(D/'individual.csv',index=False)
 f['abs_err']=abs(f.error);summary=f.groupby(['dataset','radial','model']).agg(fields=('field','size'),MAE=('abs_err','mean'),accuracy=('accuracy','mean'),bias=('error','mean'),false_protected=('false_protected','mean'),false_unprotected=('false_unprotected','mean'),max_grid_delta=('grid_delta','max'),max_step_disagreement=('step_disagreement','max')).reset_index();summary.to_csv(D/'metrics.csv',index=False);print(summary.to_string(index=False),flush=True)
