"""Run from the repository with numpy, scipy, matplotlib and pandas."""
from pathlib import Path
import sys,json
import pandas as pd
import numpy as np
out=Path(__file__).resolve().parent
repo=out.parents[1]
sys.path.insert(0,str(repo/'src'))
from three_phase_trap.refined_averaging import refined_radial_predictions,domain_margins,gradient_variation_bound,corrected_centre_state
from three_phase_trap.external_spectral import radial_predictions,values
root=repo/'outputs/pra_counterrotating_multipoles'
base=root/'external_v6_v10/raw/V10_general'
r=root/'external_v13_v19'
a=r/'analysis'
c=r/'raw/V18_research/data'
n=r/'raw/V19_research/data'
read=pd.read_csv
def rows(p):return json.loads(Path(p).read_text())['rows']
def save(d,f):d.to_csv(out/(f+'.csv'),index=False,float_format='%.9g')
df=read(n/'dynamic_individual.csv')
central=read(c/'individual.csv')
legacy=read(a/'V5_transfer_individual.csv')
reg=read(a/'case_registry.csv')
p=read(a/'V19_per_field_recomputed.csv').query("model=='V19'").merge(reg[['dataset','field','label','spectrum_sha256','starts_sha256']],on=['dataset','field'],validate='one_to_one')
h=p[p.dataset.isin(['v10_holdout','mixed_external'])].copy()
rad=h[h.field<80]
non=h[h.field>=80]
fem=h[h.category=='FEM_h50_sym']
new=p[p.dataset.str.startswith('new_')]
stress=p[p.dataset=='v17_long']
u=read(a/'V18_per_field_recomputed.csv').query("model=='best'")
u1=u[u.dataset=='new_fields_1000']
u5=u[u.dataset=='new_fields_5000']
old=read(a/'V5_transfer_cases.csv').rename(columns={'V19_error_pp':'error'})
ret=[]
def metrics(name,b):
 err=b.error.abs()
 ret.append([name,len(b),b.RF.mean(),b.pred.mean(),b.error.mean(),err.mean(),err.median(),err.quantile(.9),err.max(),sum(err<=2),sum(err<=5),b.accuracy.mean()])
for name,b in [('main',h),('radial',rad),('noncentral',non),('fem',fem),('C1000',u1),('C5000',u5),('N5000',new),('stress',stress),('retro',old),*h.groupby('category'),*new.groupby('dataset'),*old.groupby('regime'),('pairs_low',rad.query('field<64 and field%2==0')),('pairs_high',rad.query('field<64 and field%2==1'))]:metrics(name,b)
scores=pd.DataFrame(ret,columns='group J RF pred bias MAE median p90 max le2 le5 agree'.split())
save(scores,'summary')
print(scores.round(3).to_string(index=False))
print(h[h.error.abs()>5][['field','label','RF','pred','error']].to_string(index=False))
print('spectra',len(h.spectrum_sha256.unique()),h.starts_sha256.nunique(),len(set(stress.spectrum_sha256)&set(h.spectrum_sha256)))
for b in (h,new,stress):
 z=df.merge(b[['dataset','field','error']],on=['dataset','field'])
 assert np.allclose(z.groupby(['dataset','field']).apply(lambda x:100*(x.V19-x.RF).mean()-x.error.iloc[0]).values,0)
save(pd.concat([p,u1,u5]),'conditions')
conf=[]
def confusion(name,x):
 y=x.RF;yp=x.V19 if 'V19' in x else x.best
 tn,fp,fn,tp=np.bincount(y*2+yp,minlength=4)
 conf.append([name,len(y),tp,fp,fn,tn,100*tp/(tp+fp),100*tp/(tp+fn),100*(tp+tn)/len(y)])
m=df[df.dataset.isin(h.dataset)]
for name,x in [('main',m),('central',m[m.field<80]),('noncentral',m[m.field>=80]),('FEM',m[m.field.between(100,105)]),('C1',central[central.dataset=='new_fields_1000']),('C5',central[central.dataset=='new_fields_5000']),('N5',df[df.dataset.str.startswith('new_')]),('mixed',df[df.dataset=='new_mixed']),('leading',df[df.dataset=='new_leading']),('stress',df[df.dataset=='v17_long']),('retro',legacy)]:confusion(name,x)
conf=pd.DataFrame(conf,columns='group M TP FP FN TN precision recall accuracy'.split())
save(conf,'confusion')
print(conf.round(3).to_string(index=False))
abl=[]
for source,protocol,starts in [('same_field_holdout',base/'protocol.json',base/'starts_holdout.txt'),('new_fields_5000',c/'new_protocol.json',c/'new_starts.txt')]:
 st=np.loadtxt(starts)
 for spec in rows(protocol)[:80]:
  i=spec['id']
  z=central[(central.dataset==source)&(central.field==i)].sort_values('start')
  assert np.array_equal(z.start,np.arange(len(st)))
  args=spec['terms'],spec['g'],spec['eta'],st
  preds=dict(zip(['U','mu','base244'],radial_predictions(*args)))
  for lam,ps,key in [(0,False,'chi'),(0,True,'PS'),(.5,False,'D'),(.5,True,'full')]:
   preds[key]=refined_radial_predictions(*args,phase=spec['phase'],lam=lam,correct=ps)
  assert np.array_equal(preds['full'],z.best) and np.array_equal(preds['base244'],z.V10)
  for key,y in preds.items():
   abl.append([source,i,key,100*(y.mean()-z.RF.mean()),100*np.mean(y==z.RF)])
ab=pd.DataFrame(abl,columns='group field variant error agreement'.split())
save(ab,'ablation')
print(ab.assign(MAE=ab.error.abs()).groupby(['group','variant']).mean().round(4))
print('late',read(a/'V17_survival_recomputed.csv').query('n==64 and steps==256').groupby('T').retained.sum())
print('controls',read(a/'numerical_controls.csv').query("dataset in ['new_mixed','new_leading']").sum(numeric_only=True))
print('old',old.loc[old.error.abs().idxmax()])

