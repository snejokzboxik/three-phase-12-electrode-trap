from model import *
import pandas as pd,json,sys
from pathlib import Path
from scipy.stats import qmc,t
D=Path(__file__).resolve().parents[1]/'data'/'local_test';D.mkdir(exist_ok=True)
pairs=[(3,8),(4,10),(6,11)];scales=[.5,1,2];energies=[.6,1.3]
def ci(x):
 v=100*np.asarray(x).reshape(8,-1).mean(axis=1);m=v.mean();h=t.ppf(.975,7)*v.std(ddof=1)/np.sqrt(8);return m,m-h,m+h
if sys.argv[1]=='prepare':
 rows=[]
 for i,e in enumerate(energies):
  u=np.concatenate([qmc.Sobol(4,scramble=True,seed=31091206+104729*j).random_base2(6) for j in range(8)]);r=RHO*np.sqrt(u[:,0]);ang=2*np.pi*u[:,1];v=np.sqrt(e*u[:,2]);th=2*np.pi*u[:,3];np.savetxt(D/f'starts_{i}.txt',np.c_[r*np.cos(ang),r*np.sin(ang),v*np.cos(th),v*np.sin(th)],fmt='%.17g')
  jobs=set()
  for p,n in pairs:
   for s in [1,2]:
    g=G*scales[s];old,new,micro,cap,sat,feasible=rules(p,n,g,e);local=local_rule(p,n,g,e);bs=sorted(set([0,5,10,15,old,new,micro,local]));rows.append(dict(i=i,p=p,n=n,s=s,scale=scales[s],g=g,eta=e,old=old,new=new,micro=micro,local=local,bs=bs))
    for b in bs:jobs.add((p,n,s,b))
  np.savetxt(D/f'jobs_{i}.txt',sorted(jobs),fmt='%d')
  for folder in ['y128','y64','dop64']:(D/f'e{i}'/folder).mkdir(exist_ok=True,parents=True)
 (D/'protocol.json').write_text(json.dumps(dict(g_ref=G,chi=CHI,rho_i=RHO,seed=31091206,points=512,scrambles=8,energies=energies,pairs=pairs,scales=[1,2],horizon=1000,phase=0,selection='Frozen local radius min(a_mu,a_chi), optimize analytical measure on grid 0:0.1:1.5 without global cap. Grid RF points 0,.5,1,1.5 and all rule choices. No recalibration. RF grid oracle is in-sample descriptive only.',rows=rows),indent=2))
else:
 rows=json.loads((D/'protocol.json').read_text())['rows'];out=[];diags=[];checks=[]
 for r in rows:
  i,p,n,s,g,eta=[r[k] for k in ['i','p','n','s','g','eta']];st=np.loadtxt(D/f'starts_{i}.txt');vals={}
  for b in r['bs']:
   v={}
   for folder in ['y128','y64','dop64']:
    a=pd.read_csv(D/f'e{i}'/folder/f'{p}_{n}_{s}_{b}.csv');assert len(a)==512 and np.array_equal(a.id,np.arange(512)) and a.status.isin([0,1,2]).all() and a.exit_rf.between(0,1000).all();v[folder]=(a.status.to_numpy()==1).astype(int)
   ok=v['y128'];vals[b]=ok;d={**{k:x for k,x in r.items() if k!='bs'},'b':b,'rf_pct':100*ok.mean(),'a_mu':aperture(p,n,g,b/10),'a_chi':adiabatic_radius(p,n,g,b/10),'chi_wall':g*(p-1+b/10*(n-1))}
   for name,a in [('plain',1.),('micro',d['a_mu']),('local',min(d['a_mu'],d['a_chi']))]:
    pr=classify_at(st,a,p,n,b/10);d.update({f'{name}_quad_pct':100*measure_at(a,p,n,b/10,eta),f'{name}_sample_pct':100*pr.mean(),f'{name}_false_safe':int((pr&~ok.astype(bool)).sum()),f'{name}_false_loss':int((~pr&ok.astype(bool)).sum()),f'{name}_accuracy_pct':100*(pr==ok).mean()})
   diags.append(d)
   for m in ['y64','dop64']:checks.append(dict(p=p,n=n,eta=eta,scale=r['scale'],b=b,method=m,net_pp=100*(v[m]-ok).mean(),disagreement_pct=100*(v[m]!=ok).mean()))
  d={**{k:x for k,x in r.items() if k!='bs'},'base_pct':100*vals[0].mean()};best=max(r['bs'],key=lambda b:(vals[b].sum(),-b));d['grid_best']=best;d['grid_best_pct']=100*vals[best].mean()
  for k in ['old','new','micro','local']:
   v=vals[r[k]];d[f'{k}_pct']=100*v.mean();m,l,h=ci(v-vals[0]);d.update({f'{k}_gain_pp':m,f'{k}_gain_lo':l,f'{k}_gain_hi':h})
  for k in ['old','new','micro']:
   m,l,h=ci(vals[r['local']]-vals[r[k]]);d.update({f'local_minus_{k}_pp':m,f'local_minus_{k}_lo':l,f'local_minus_{k}_hi':h})
  out.append(d)
 a=pd.DataFrame(out);a.to_csv(D/'policy.csv',index=False);d=pd.DataFrame(diags);d.to_csv(D/'diagnostics.csv',index=False);c=pd.DataFrame(checks);c.to_csv(D/'convergence.csv',index=False)
 scores={}
 for key,z in [('all',d),('above_chi',d[d.chi_wall>CHI]),('below_chi',d[d.chi_wall<=CHI])]:
  scores[key]={'n':len(z),**{m:dict(mae_pp=float((z[f'{m}_quad_pct']-z.rf_pct).abs().mean()),bias_pp=float((z[f'{m}_quad_pct']-z.rf_pct).mean()),accuracy_pct=float(z[f'{m}_accuracy_pct'].mean()),false_safe=int(z[f'{m}_false_safe'].sum()),false_loss=int(z[f'{m}_false_loss'].sum())) for m in ['plain','micro','local']}}
 scores['policy']={k:float(a[f'{k}_gain_pp'].mean()) for k in ['old','new','micro','local']};scores['policy']['local_minus_micro_mean']=float(a.local_minus_micro_pp.mean());scores['policy']['local_negative_ci']=int((a.local_gain_hi<0).sum());scores['policy']['local_better_micro_ci']=int((a.local_minus_micro_lo>0).sum());scores['policy']['local_worse_micro_ci']=int((a.local_minus_micro_hi<0).sum());scores['policy']['local_changed']=int((a.local!=a.micro).sum());scores['max_step_pp']=float(c[c.method=='y64'].net_pp.abs().max());scores['max_dop_pp']=float(c[c.method=='dop64'].net_pp.abs().max());scores['integrations']=len(d)*512*3
 (D/'metrics.json').write_text(json.dumps(scores,indent=2));print(json.dumps(scores,indent=2));print(a[['p','n','eta','scale','old','new','micro','local','base_pct','micro_pct','local_pct','grid_best_pct','local_minus_micro_pp','local_minus_micro_lo','local_minus_micro_hi']].to_string(index=False))
