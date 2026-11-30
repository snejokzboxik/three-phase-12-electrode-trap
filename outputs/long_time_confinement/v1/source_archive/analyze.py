from pathlib import Path
import numpy as np,pandas as pd, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import t
from scipy.optimize import least_squares
import re
P=Path(__file__).parent
rows=[]; comparisons=[]; fits=[]; late=[]; tables={};
for p in sorted(P.glob('*_simd_s*_n2048_N*.csv')):
 m=re.fullmatch(r'(matched|equal)_simd_s(\d+)_n2048_N(\d+)\.csv',p.name); norm,step,N=m.group(1),int(m.group(2)),int(m.group(3)); d=pd.read_csv(p); assert len(d)==6144 and d.groupby('scheme').size().eq(2048).all() and not d.duplicated(['scheme','id']).any();tables[norm,step,N]=d
 for scheme,g in d.groupby('scheme'):
  rep=g.assign(ret=g.status==0).groupby('replicate').ret.mean(); mu=rep.mean(); se=rep.std(ddof=1)/np.sqrt(len(rep)); hw=t.ppf(.975,7)*se
  rows.append(dict(normalization=norm,steps=step,N=N,scheme=scheme,retained=(g.status==0).sum(),escaped=(g.status==1).sum(),unresolved=(g.status==2).sum(),fraction=mu,ci_lo=max(0,mu-hw),ci_hi=min(1,mu+hw),replicate_se=se))
  if N!=1000 and (norm,step,1000) in tables:
   pass
s=pd.DataFrame(rows).sort_values(['normalization','steps','N','scheme']);s.to_csv(P/'survival_summary.csv',index=False)
for (norm,step,N),d in tables.items():
 if (norm,32,N) in tables and step==64:
  a=tables[norm,32,N].merge(d,on=['scheme','id'],suffixes=('_32','_64')); 
  for scheme,g in a.groupby('scheme'):
   x=g.status_32==0;y=g.status_64==0;comparisons.append(dict(normalization=norm,N=N,scheme=scheme,retained32=x.sum(),retained64=y.sum(),disagreement=(x!=y).sum(),only32=(x&~y).sum(),only64=(~x&y).sum(),delta_pp=100*(y.mean()-x.mean())))
 if N>1000 and (norm,step,1000) in tables:
  a=tables[norm,step,1000].merge(d,on=['scheme','id'],suffixes=('_1000','_later'))
  for scheme,g in a.groupby('scheme'):
   x=g.status_1000==0;y=g.status_later==0;assert not (~x&y).any();loss=x&~y;rep=g.assign(loss=loss).groupby('replicate_1000').loss.mean();h=t.ppf(.975,7)*rep.std(ddof=1)/np.sqrt(8);late.append(dict(normalization=norm,steps=step,N=N,scheme=scheme,initial_survivors=x.sum(),late_losses=loss.sum(),conditional_late_fraction=loss.sum()/x.sum(),loss_pp=100*rep.mean(),loss_ci_lo_pp=100*max(0,rep.mean()-h),loss_ci_hi_pp=100*min(1,rep.mean()+h)))
pd.DataFrame(comparisons).to_csv(P/'step_comparison.csv',index=False);pd.DataFrame(late).to_csv(P/'late_losses.csv',index=False)
# Descriptive tail fits only. Monotone survival values are nested and correlated; residual RMS is NOT a likelihood or model selection criterion.
for (norm,step,scheme),g in s.groupby(['normalization','steps','scheme']):
 g=g.sort_values('N');
 for cut in [1000,3000]:
  a=g[g.N>=cut];x=a.N.to_numpy()/cut;y=a.fraction.to_numpy();
  if len(x)<3:continue
  for kind in ['power_zero','power_plateau','exp_zero','exp_plateau','log_const']:
   plateau='plateau' in kind
   if kind=='log_const':
    pred=np.full(len(x),y.mean());param=[y.mean(),0,0]
   else:
    base=(lambda x,k:x**(-k)) if kind.startswith('power') else (lambda x,k:np.exp(-k*(x-1)))
    def fun(q):
     ss,A,k=q if plateau else (0,*q);return ss+A*base(x,k)-y
    candidates=[]
    for k in [.001,.03,.2,1,5]:
     z=least_squares(fun,[y[-1]*.9,y[0]-y[-1]*.9,k] if plateau else [y[0],k],bounds=(0,[1,1,100] if plateau else [1,100]),max_nfev=1000);candidates.append(z)
    z=min(candidates,key=lambda z:np.linalg.norm(z.fun));param=z.x if plateau else [0,*z.x];pred=fun(z.x)+y
   fits.append(dict(normalization=norm,steps=step,scheme=scheme,fit_start=cut,n_points=len(x),model=kind,S_inf=param[0],A=param[1],rate_or_alpha=param[2],rmse_pp=100*np.sqrt(np.mean((pred-y)**2)),note='descriptive only; no independence or proof'))
pd.DataFrame(fits).to_csv(P/'descriptive_tail_fits.csv',index=False)
for norm,g in s.groupby('normalization'):
 fig,ax=plt.subplots(figsize=(8,5)); colors=dict(R='tab:blue',S='tab:orange',D='tab:green')
 for (step,scheme),q in g.groupby(['steps','scheme']):
  q=q.sort_values('N');ax.plot(q.N,100*q.fraction,marker='o' if step==32 else 's',ls='-' if step==32 else '--',color=colors[scheme],label=f'{scheme}, {step} steps/RF');ax.fill_between(q.N,100*q.ci_lo,100*q.ci_hi,alpha=.1,color=colors[scheme]);
 ax.set_xscale('log');ax.set(xlabel='RF periods',ylabel='Retention (%)',title=f'{norm}: 2048 common starts per scheme');ax.legend();ax.grid(alpha=.2);fig.tight_layout();fig.savefig(P/f'{norm}_survival.png',dpi=180);plt.close(fig)
print(s[['normalization','steps','N','scheme','retained','fraction']].to_string(index=False));print(pd.DataFrame(comparisons).to_string(index=False))
