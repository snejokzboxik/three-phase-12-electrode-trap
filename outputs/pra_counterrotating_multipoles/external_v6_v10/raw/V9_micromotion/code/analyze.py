from model import *
import pandas as pd,json
from pathlib import Path
from scipy.stats import t
D=Path(__file__).resolve().parents[1]/'data';P=json.loads((D/'protocol.json').read_text());rows=json.loads((D/'selection.json').read_text())
def load(r,b,folder):
 a=pd.read_csv(D/f'e{r["i"]}'/folder/f'{r["p"]}_{r["n"]}_{r["s"]}_{b}.csv');N=256 if folder=='discovery64' else 1024
 assert len(a)==N and np.array_equal(a.id,np.arange(N)) and a.status.isin([0,1,2]).all() and a.exit_rf.between(0,1000).all() and (a.loc[a.status==1,'exit_rf']==1000).all()
 return (a.status.to_numpy()==1).astype(int)
def ci(x):
 v=100*np.asarray(x).reshape(8,-1).mean(axis=1);m=v.mean();h=t.ppf(.975,7)*v.std(ddof=1)/np.sqrt(8);return m,m-h,m+h
def diagnostic(st,ok,p,n,g,b,eta):
 a=aperture(p,n,g,b);out=dict(a=a,rf_pct=100*ok.mean())
 for name,c in [('plain',False),('micro',True)]:
  pred=classify(st,p,n,g,b,c);out.update({f'{name}_quad_pct':100*measure(p,n,g,b,eta,correct=c),f'{name}_sample_pct':100*pred.mean(),f'{name}_false_safe':int((pred&~ok.astype(bool)).sum()),f'{name}_false_loss':int((~pred&ok.astype(bool)).sum()),f'{name}_accuracy_pct':100*(pred==ok).mean()})
 return out
out=[];diagn=[];checks=[];sc=[]
for r in rows:
 i,p,n,s,g,eta=[r[k] for k in ['i','p','n','s','g','eta']];st=np.loadtxt(D/f'confirm_{i}.txt');st0=np.loadtxt(D/f'discovery_{i}.txt');vv={k:load(r,0 if k=='base' else r[k],'confirm128') for k in ['base','old','new','micro','best']};d={**r,**{f'{k}_pct':100*x.mean() for k,x in vv.items()}}
 for a,b in [('old','base'),('new','base'),('micro','base'),('best','base'),('micro','old'),('micro','new'),('micro','best')]:
  m,l,h=ci(vv[a]-vv[b]);d.update({f'{a}_minus_{b}_pp':m,f'{a}_minus_{b}_lo':l,f'{a}_minus_{b}_hi':h})
 for b in sorted(set([0,r['old'],r['new'],r['micro'],r['best']])):
  a=load(r,b,'confirm128');diagn.append({**r,'b':b,**diagnostic(st,a,p,n,g,b/10,eta)})
  for folder in ['confirm64','dop64']:
   x=load(r,b,folder);checks.append({**r,'b':b,'method':folder,'net_pp':100*(x-a).mean(),'disagreement_pct':100*(x!=a).mean()})
 for b in sorted(set([0,3,6,9,12,15,r['old'],r['new'],r['micro']])):
  sc.append({**r,'b':b,**diagnostic(st0,load(r,b,'discovery64'),p,n,g,b/10,eta)})
 out.append(d)
a=pd.DataFrame(out);a.to_csv(D/'confirmation.csv',index=False);c=pd.DataFrame(checks);c.to_csv(D/'convergence.csv',index=False);d=pd.DataFrame(diagn);d.to_csv(D/'diagnostic_confirmation.csv',index=False);pd.DataFrame(sc).to_csv(D/'diagnostic_discovery.csv',index=False)
def score(d):
 return {k:dict(mae_quad_pp=float((d[f'{k}_quad_pct']-d.rf_pct).abs().mean()),bias_quad_pp=float((d[f'{k}_quad_pct']-d.rf_pct).mean()),mae_sample_pp=float((d[f'{k}_sample_pct']-d.rf_pct).abs().mean()),accuracy_pct=float(d[f'{k}_accuracy_pct'].mean()),false_safe=int(d[f'{k}_false_safe'].sum()),false_loss=int(d[f'{k}_false_loss'].sum())) for k in ['plain','micro']}
metrics=dict(confirmation_unique=len(d),discovery_unique=len(sc),new_integrations=len(sc)*256+len(d)*1024*3,confirm_diagnostics=score(d),max_step_pp=float(c[c.method=='confirm64'].net_pp.abs().max()),max_dop_pp=float(c[c.method=='dop64'].net_pp.abs().max()),max_disagreement_pct=float(c.disagreement_pct.max()))
for label,grp in [('all',a),('changed',a[a.micro!=a.new]),('low',a[a.eta==.4]),('high',a[a.eta==1.8])]:
 metrics[label]=dict(n=len(grp),**{f'{k}_gain_mean':float(grp[f'{k}_minus_base_pp'].mean()) for k in ['old','new','micro','best']},**{f'micro_minus_{k}_mean':float(grp[f'micro_minus_{k}_pp'].mean()) for k in ['old','new','best']},micro_negative_ci=int((grp.micro_minus_base_hi<0).sum()),micro_worse_new_ci=int((grp.micro_minus_new_hi<0).sum()),micro_better_new_ci=int((grp.micro_minus_new_lo>0).sum()),**{f'{k}_beta_mean':float(grp[k].mean()/10) for k in ['old','new','micro','best']})
(D/'metrics.json').write_text(json.dumps(metrics,indent=2));print(json.dumps(metrics,indent=2));print(a[['p','n','eta','scale','old','new','micro','best','base_pct','old_pct','new_pct','micro_pct','best_pct','micro_minus_new_pp','micro_minus_new_lo','micro_minus_new_hi']].to_string(index=False))
