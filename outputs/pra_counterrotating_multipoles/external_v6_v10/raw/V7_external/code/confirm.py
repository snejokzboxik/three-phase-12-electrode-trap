from pathlib import Path
import numpy as np,pandas as pd,sys,json
from scipy.stats import qmc,t
D=Path(__file__).resolve().parents[1]/'data'; rule=pd.read_csv(D/'frozen_rule_results.csv'); E={'025':.25,'2':2.}; scales=[.5,1,2]
def ncanon(p,n,b):return 8 if p==5 and b==0 else n
if len(sys.argv)>1 and sys.argv[1]=='prepare':
 u=np.concatenate([qmc.Sobol(4,scramble=True,seed=20281206+104729*k).random_base2(7) for k in range(8)]);r=.9375*np.sqrt(u[:,0]);a=2*np.pi*u[:,1];v=np.sqrt(u[:,2]);b=2*np.pi*u[:,3];z=np.c_[r*np.cos(a),r*np.sin(a),v*np.cos(b),v*np.sin(b)]
 for e,eta in E.items():
  zz=z.copy();zz[:,2:]*=np.sqrt(eta);np.savetxt(D/f'confirm_starts_eta{e}.txt',zz,fmt='%.17g');jobs=set()
  for x in rule[rule.eta==eta].itertuples():
   p,n,s=int(x.p),int(x.n),scales.index(x.scale)
   for B in [0,x.beta_pred,x.beta_grid_best,.7,1.5]:
    b=round(B*10);jobs.add((p,ncanon(p,n,b),s,b))
  np.savetxt(D/f'confirm_jobs_eta{e}.txt',sorted(jobs),fmt='%d');(D/f'eta{e}'/'confirm128').mkdir(exist_ok=True)
 sys.exit()
def get(e,p,n,s,B):
 b=round(B*10);a=pd.read_csv(D/f'eta{e}'/'confirm128'/f'{p}_{ncanon(p,n,b)}_{s}_{b}.csv');assert len(a)==1024 and np.array_equal(a.id,np.arange(1024)) and not (a.status==3).any();return (a.status.to_numpy()==1).astype(int)
def ci(x):
 r=x.reshape(8,128).mean(axis=1)*100;m=r.mean();h=t.ppf(.975,7)*r.std(ddof=1)/np.sqrt(8);return m,m-h,m+h
rows=[]
for e,eta in E.items():
 for x in rule[rule.eta==eta].itertuples():
  p,n,s=int(x.p),int(x.n),scales.index(x.scale);base=get(e,p,n,s,0);pred=get(e,p,n,s,x.beta_pred);best=get(e,p,n,s,x.beta_grid_best);f07=get(e,p,n,s,.7);f15=get(e,p,n,s,1.5);m,l,h=ci(pred-base);b,bl,bh=ci(best-base);d,dl,dh=ci(pred-best)
  rows.append(dict(p=p,n=n,eta=eta,scale=x.scale,beta_pred=x.beta_pred,beta_grid_choice=x.beta_grid_best,baseline_pct=100*base.mean(),retention_pred_pct=100*pred.mean(),retention_grid_choice_pct=100*best.mean(),gain_pred_pp=m,gain_pred_lo=l,gain_pred_hi=h,gain_grid_choice_pp=b,gain_grid_choice_lo=bl,gain_grid_choice_hi=bh,pred_minus_grid_pp=d,pred_minus_grid_lo=dl,pred_minus_grid_hi=dh,gain_beta07_pp=100*(f07-base).mean(),gain_beta15_pp=100*(f15-base).mean()))
a=pd.DataFrame(rows);a.to_csv(D/'confirm_results.csv',index=False)
metrics=dict(unique_jobs=sum(1 for _ in D.glob('eta*/confirm128/*.csv')),mean_gain_pred_pp=a.gain_pred_pp.mean(),mean_gain_grid_choice_pp=a.gain_grid_choice_pp.mean(),mean_pred_minus_grid_pp=a.pred_minus_grid_pp.mean(),mean_gain_beta07_pp=a.gain_beta07_pp.mean(),mean_gain_beta15_pp=a.gain_beta15_pp.mean(),n_gain_positive_ci=int((a.gain_pred_lo>0).sum()),n_gain_negative_ci=int((a.gain_pred_hi<0).sum()),n_negative=int((a.gain_pred_pp<0).sum()),n_zero=int((a.gain_pred_pp==0).sum()),n_within_2pp_of_grid_choice=int((a.pred_minus_grid_pp>=-2).sum()),n_pred_worse_grid_ci=int((a.pred_minus_grid_hi<0).sum()))
(D/'confirm_metrics.json').write_text(json.dumps(metrics,indent=2));print(json.dumps(metrics,indent=2));print(a.to_string(index=False));print(a.groupby('eta')[['gain_pred_pp','gain_grid_choice_pp','gain_beta07_pp','gain_beta15_pp']].mean())
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'svg.fonttype':'none','savefig.dpi':240})
fig,ax=plt.subplots(figsize=(8,6.6),layout='constrained');y=np.arange(len(a));z=a.gain_pred_pp;ax.errorbar(z,y-.12,xerr=[z-a.gain_pred_lo,a.gain_pred_hi-z],fmt='o',ms=4,color='#0072B2',capsize=2,label='Frozen rule');z=a.gain_grid_choice_pp;ax.errorbar(z,y+.12,xerr=[z-a.gain_grid_choice_lo,a.gain_grid_choice_hi-z],fmt='s',ms=3.5,color='#D55E00',capsize=2,label='Grid choice (selected before confirmation)');ax.axvline(0,color='.45',lw=1);ax.set_yticks(y,[f'η={r.eta:g} ({r.p},{r.n}) ×{r.scale:g}' for r in a.itertuples()]);ax.invert_yaxis();ax.set_xlabel('Independent-start RF retention gain (pp)');ax.grid(axis='x',color='.91');ax.legend(frameon=False,loc='lower right');
for ext in ('pdf','png','svg'):fig.savefig(D.parent/'figures'/f'Fig05_independent_confirmation.{ext}',bbox_inches='tight',pad_inches=.08)
