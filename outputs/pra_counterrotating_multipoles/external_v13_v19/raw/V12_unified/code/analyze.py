import json
import pandas as pd,numpy as np
from pathlib import Path
r=Path(__file__).resolve().parents[1]/'data'; a=pd.read_csv(r/'v11_main_summary.csv'); rows=[]
for grp in ['history','mixed','new']:
 for l in (r/f'jobs_{grp}.txt').read_text().splitlines():
  j=int(l.split()[0]); ref=a[a.id==j].iloc[0]; old=next(v['old_id'] for v in json.load(open(r/'v11_protocol.json'))['rows'] if v['id']==j) if grp=='mixed' else j
  x=pd.read_csv(r/f'all_16_{grp}'/f'{j}.csv'); y=pd.read_csv(r/f'reference_{grp}'/f'{old}.csv'); assert len(x)==len(y)==512 and (x.id==y.id).all(); rows.append(dict(id=j,group=grp,label=ref.label,category=ref.category,rf_stored=ref.rf,rf_reference=(y.status==1).mean()*100,unified=(x.status==1).mean()*100,agreement=100*((x.status==1)==(y.status==1)).mean(),unknown=(x.status==3).sum(),O4=ref.O4_hybrid));
b=pd.DataFrame(rows);b['err']=abs(b.unified-b.rf_reference);b.to_csv(r/'main_summary.csv',index=False); print('n',len(b),'unknown',sum(b.unknown),'MAE',b.err.mean(),'max',b.err.max(),'agreement',b.agreement.mean(),'ref mismatch',(abs(b.rf_stored-b.rf_reference)>1e-8).sum()); print(b.sort_values('err',ascending=False).head(8).to_string(index=False)); print(b.groupby('group').err.mean())
a=pd.read_csv(r/'v11_focus_summary.csv').set_index('id');rows=[]
for j in a.index:
 y=pd.read_csv(r/'reference_focus128'/f'{j}.csv').status==1
 for n in [2,4,8,16,32,64,128]:
  for method,folder in [('unified',f'run_{n}'),('ordinary',f'ref_{n}')]:
   path=r/folder/f'{j}.csv'
   if not path.exists():continue
   d=pd.read_csv(path);x=d.status==1; rows.append(dict(id=j,label=a.loc[j,'label'],method=method,steps=n,rf=100*y.mean(),retention=100*x.mean(),error=100*abs(x.mean()-y.mean()),agreement=100*(x==y).mean(),unknown=(d.status==3).sum(),O4=a.loc[j,'O4_hybrid']))
f=pd.DataFrame(rows);f.to_csv(r/'focus_comparison.csv',index=False);print(f.groupby(['method','steps'])[['error','agreement','unknown']].mean())
