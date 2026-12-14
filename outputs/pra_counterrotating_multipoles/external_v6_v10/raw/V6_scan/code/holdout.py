"""Prepare selected independent-start cases, then summarize them after integration."""
import numpy as np,pandas as pd,sys
from scipy.stats import qmc,t
from pathlib import Path
D=Path(__file__).resolve().parents[1]/'data';cv=pd.read_csv(D/'chi_leave_pair_out.csv');o=pd.read_csv(D/'optima.csv');smap={.5:0,1:1,2:2}
def canonical(p,n,b):return (3 if p==2 else 8 if p==4 else n) if b==0 else n
if len(sys.argv)>1 and sys.argv[1]=='prepare':
 u=np.concatenate([qmc.Sobol(4,scramble=True,seed=20262206+104729*k).random_base2(7) for k in range(8)]);r=.9375*np.sqrt(u[:,0]);a=2*np.pi*u[:,1];v=np.sqrt(u[:,2]);b=2*np.pi*u[:,3];np.savetxt(D/'holdout_starts.txt',np.c_[r*np.cos(a),r*np.sin(a),v*np.cos(b),v*np.sin(b)],fmt='%.17g');jobs=set()
 for row in cv.itertuples():
  p,n,s=int(row.p),int(row.n),smap[row.scale];best=o[(o.p==p)&(o.n==n)&(o.scale==row.scale)].iloc[0].beta_best
  for B in [0,row.beta_pred,best,.7,1.5]:
   b=round(B*10);jobs.add((p,canonical(p,n,b),s,b))
 np.savetxt(D/'holdout_jobs.txt',sorted(jobs),fmt='%d');sys.exit(0)
def get(p,n,s,b):
 b=round(b*10);n=canonical(p,n,b);r=pd.read_csv(D/'holdout128'/f'{p}_{n}_{smap[s]}_{b}.csv');assert len(r)==1024 and np.array_equal(r.id,np.arange(1024)) and not (r.status==3).any();return (r.status.to_numpy()==1).astype(int)
def ci(x):
 r=x.reshape(8,128).mean(axis=1)*100;m=r.mean();h=t.ppf(.975,7)*r.std(ddof=1)/np.sqrt(8);return m,m-h,m+h
rows=[]
for j in cv.itertuples():
 p,n,s=int(j.p),int(j.n),j.scale;x=get(p,n,s,0);best=o[(o.p==p)&(o.n==n)&(o.scale==s)].iloc[0].beta_best;pr=get(p,n,s,j.beta_pred);ob=get(p,n,s,best);b7=get(p,n,s,.7);b15=get(p,n,s,1.5);m,l,h=ci(pr-x);delta,dl,dh=ci(ob-x);dif,difl,difh=ci(pr-ob)
 rows.append(dict(p=p,n=n,scale=s,beta_pred=j.beta_pred,beta_grid_best=best,baseline=100*x.mean(),retention_pred=100*pr.mean(),retention_grid_best=100*ob.mean(),retention_beta07=100*b7.mean(),retention_beta15=100*b15.mean(),delta_pred_pp=m,delta_pred_lo=l,delta_pred_hi=h,delta_grid_pp=delta,delta_grid_lo=dl,delta_grid_hi=dh,pred_minus_grid_pp=dif,pred_minus_grid_lo=difl,pred_minus_grid_hi=difh))
a=pd.DataFrame(rows);a.to_csv(D/'holdout_summary.csv',index=False)
print('mean gains predicted / observed-grid choice / fixed 0.7 / fixed 1.5:',a.delta_pred_pp.mean(),a.delta_grid_pp.mean(),(a.retention_beta07-a.baseline).mean(),(a.retention_beta15-a.baseline).mean())
print('4,8 scale=1, beta1.2 minus beta0.7: ',ci(get(4,8,1,1.2)-get(4,8,1,.7)))
# Publication-style independent confirmation of selected parameter values.
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.size':9,'pdf.fonttype':42,'svg.fonttype':'none','axes.spines.top':False,'axes.spines.right':False,'savefig.dpi':240})
fig,ax=plt.subplots(figsize=(8,6.6),layout='constrained');y=np.arange(len(a));z=a.delta_pred_pp;ax.errorbar(z,y-.12,xerr=[z-a.delta_pred_lo,a.delta_pred_hi-z],fmt='o',ms=4,color='#0072B2',capsize=2,label='Gradient rule (held-out pair)');z=a.delta_grid_pp;ax.errorbar(z,y+.12,xerr=[z-a.delta_grid_lo,a.delta_grid_hi-z],fmt='s',ms=3.5,color='#D55E00',capsize=2,label='Best beta from original grid');ax.axvline(0,color='.45',lw=1);ax.set_yticks(y,[f'({r.p},{r.n}) ×{r.scale:g}' for r in a.itertuples()]);ax.invert_yaxis();ax.set_xlabel('Independent-start RF retention change (pp)');ax.set_ylabel('Orders and leading-field scale');ax.grid(axis='x',color='.91');ax.legend(frameon=False,loc='lower right');
for ext in ('pdf','png','svg'):fig.savefig(D.parent/'figures'/f'Fig06_holdout_confirmation.{ext}',bbox_inches='tight',pad_inches=.08)
