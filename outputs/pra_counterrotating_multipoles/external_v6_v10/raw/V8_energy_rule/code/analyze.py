from pathlib import Path
import numpy as np,pandas as pd,json,sys
from scipy.stats import t
D=Path(__file__).resolve().parents[1]/'data';P=json.loads((D/'protocol.json').read_text()); rows=P['predictions']
def get(i,folder,r,b):
 a=pd.read_csv(D/f'e{i}'/folder/f"{r['p']}_{r['n']}_{r['s']}_{b}.csv");N=512 if folder.startswith('discovery') else 1024
 assert len(a)==N and np.array_equal(a.id,np.arange(N)) and a.status.isin([0,1,2]).all() and np.isfinite(a.exit_rf).all(); return (a.status.to_numpy()==1).astype(int)
def ci(x):
 v=100*x.reshape(8,-1).mean(axis=1);m=v.mean();h=t.ppf(.975,7)*v.std(ddof=1)/np.sqrt(8);return m,m-h,m+h
if sys.argv[1]=='select':
 out=[];scan=[]
 for i,e in enumerate(P['energies']):
  jobs=set()
  for r in [x for x in rows if x['eta']==e]:
   bs=sorted(set(P['coarse']+[r['old'],r['new']]));counts={b:int(get(i,'discovery128',r,b).sum()) for b in bs};best=max(bs,key=lambda b:(counts[b],-b));out.append({**r,'best':best})
   for b,c in counts.items():scan.append({**r,'b':b,'retention_pct':100*c/512})
   for b in [0,r['old'],r['new'],best]:jobs.add((r['p'],r['n'],r['s'],b))
  np.savetxt(D/f'confirm_jobs_{i}.txt',sorted(jobs),fmt='%d')
 pd.DataFrame(scan).to_csv(D/'discovery.csv',index=False);(D/'frozen_selection.json').write_text(json.dumps(out,indent=2));sys.exit()
out=[];checks=[]
for r in json.loads((D/'frozen_selection.json').read_text()):
 i=P['energies'].index(r['eta']);v={k:get(i,'confirm128',r,r[k] if k!='base' else 0) for k in ['base','old','new','best']};d={**r,**{f'{k}_pct':100*x.mean() for k,x in v.items()}}
 for a,b in [('old','base'),('new','base'),('new','old'),('best','base'),('new','best')]:
  m,l,h=ci(v[a]-v[b]);d[f'{a}_minus_{b}_pp']=m;d[f'{a}_minus_{b}_lo']=l;d[f'{a}_minus_{b}_hi']=h
 for b in sorted(set([0,r['old'],r['new'],r['best']])):
  a=get(i,'confirm128',r,b)
  for folder in ['confirm64','dop64']:
   x=get(i,folder,r,b); checks.append(dict(p=r['p'],n=r['n'],eta=r['eta'],scale=r['scale'],b=b,method=folder,delta_pp=100*(x-a).mean(),disagreement_pct=100*(x!=a).mean()))
 out.append(d)
a=pd.DataFrame(out);a.to_csv(D/'confirmation.csv',index=False);c=pd.DataFrame(checks);c.to_csv(D/'convergence.csv',index=False)
metrics={'all':{},'changed':{},'by_energy':{},'max_abs_step_difference_pp':float(c[c.method=='confirm64'].delta_pp.abs().max()),'max_abs_dop_difference_pp':float(c[c.method=='dop64'].delta_pp.abs().max())}
for key,grp in [('all',a),('changed',a[a.old!=a.new])]+[(str(e),a[a.eta==e]) for e in P['energies']]:
 m=dict(n=len(grp),old_gain_mean=grp.old_minus_base_pp.mean(),new_gain_mean=grp.new_minus_base_pp.mean(),best_gain_mean=grp.best_minus_base_pp.mean(),new_minus_old_mean=grp.new_minus_old_pp.mean(),new_minus_best_mean=grp.new_minus_best_pp.mean(),new_worse_old=int((grp.new_minus_old_pp<0).sum()),new_better_old=int((grp.new_minus_old_pp>0).sum()),new_worse_old_ci=int((grp.new_minus_old_hi<0).sum()),new_better_old_ci=int((grp.new_minus_old_lo>0).sum()),new_negative_ci=int((grp.new_minus_base_hi<0).sum()),old_negative_ci=int((grp.old_minus_base_hi<0).sum()))
 if key in ['all','changed']:metrics[key]=m
 else:metrics['by_energy'][key]=m
(D/'metrics.json').write_text(json.dumps(metrics,indent=2));print(json.dumps(metrics,indent=2));print(a[['p','n','eta','scale','old','new','best','base_pct','old_pct','new_pct','best_pct','new_minus_old_pp','new_minus_old_lo','new_minus_old_hi']].to_string(index=False))
