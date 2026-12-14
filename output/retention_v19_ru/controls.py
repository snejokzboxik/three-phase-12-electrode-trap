from pathlib import Path
import pandas as pd,numpy as np
out=Path(__file__).resolve().parent
r=out.parents[1]/'outputs/pra_counterrotating_multipoles/external_v13_v19/raw'
c=r/'V18_research/data'; n=r/'V19_research/data'
import json
manifest=json.loads((r.parent/'IMPORT_MANIFEST.json').read_text(encoding="utf-8"))['files']
def source(path):return out.parents[1]/manifest[path.relative_to(r).as_posix()]['stored_path']
x=pd.read_csv(n/'dynamic_individual.csv')
b=pd.read_csv(c/'individual.csv')
sensitivity=[]
for name,d in [('main',x[x.dataset.isin(['v10_holdout','mixed_external'])]),('C5',b[b.dataset=='new_fields_5000'].rename(columns={'best':'V19'})),('N5',x[x.dataset.str.startswith('new_')])]:
 d=d.copy()
 d['block']=d.start//(d.groupby('field').size().iloc[0]//8)
 if name!='main':
  for (ds,i),g in d.groupby(['dataset','field']):
   path=c if name=='C5' else n
   pre='leading' if ds=='new_leading' else 'new'
   for steps in [128,256]:
    y=pd.read_csv(source(path/f'{pre}{steps}/{i}.csv')).status
    assert y.isin([0,1,2]).all()
    if steps==256:assert np.array_equal(g.RF,(y==1))
    else:d.loc[g.index,'rf128']=(y==1).astype(int).values
   if name=='N5':
    for k in ['m1_16','m1_32grid201']:
     d.loc[g.index,k]=pd.read_csv(source(n/f'slow/{ds}/{k}/{i}.csv')).retained.values
 for k in ['V19','V10','m1_16','m1_32grid201']:
  if k not in d:continue
  for rf in ['RF','rf128']:
   if rf not in d:continue
   for omit in range(-1,8):
    z=d[d.block!=omit]
    e=100*(z[k]-z[rf]).groupby(z.field).mean()
    sensitivity.append([name,k,rf,omit,e.abs().mean(),e.mean(),100*(z[k]==z[rf]).mean()])
t=pd.DataFrame(sensitivity,columns='group model reference omitted MAE bias agreement'.split())
print(t[t.omitted==-1].round(4).to_string(index=False))
print(t[t.omitted>=0].pivot(index=['group','reference','omitted'],columns='model',values='MAE').round(3))
t.to_csv(out/'sensitivity.csv',index=False)

