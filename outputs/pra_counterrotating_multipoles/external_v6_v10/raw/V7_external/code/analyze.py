from pathlib import Path
import json
from functools import lru_cache
import numpy as np,pandas as pd
from scipy.integrate import quad
from scipy.stats import t
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
R=Path(__file__).resolve().parents[1]; D=R/'data'; F=R/'figures'; cfg=json.loads((D/'protocol.json').read_text()); G=cfg['g_ref']; CHI=cfg['chi_frozen']; RI=cfg['rho_i']; pairs=[tuple(p) for p in cfg['pairs']]; scales=cfg['scales']; pred={(x['p'],x['n'],x['scale']):int(round(x['beta_pred']*10)) for x in cfg['predictions']}; E={'025':.25,'2':2.}; N=512

def name(p,n,s,b):return f'{p}_{8 if p==5 and b==0 else n}_{s}_{b}.csv'
@lru_cache(None)
def read(e,folder,p,n,s,b):
 a=pd.read_csv(D/f'eta{e}'/folder/name(p,n,s,b)); assert len(a)==N and np.array_equal(a.id,np.arange(N));assert a.status.isin([0,1,2,3]).all() and a.exit_rf.between(0,1000).all();assert not (a.status==3).any();assert (a.loc[a.status==1,'exit_rf']==1000).all();return a

def ci(x):
 x=np.asarray(x,float).reshape(8,64).mean(axis=1)*100;m=x.mean();h=t.ppf(.975,7)*x.std(ddof=1)/np.sqrt(8);return m,m-h,m+h

def angular(r,d):
 if d>=1:return 1.
 if d<=0:return 0.
 if d<=1-r*r:return d/np.sqrt(1-r*r)
 theta=np.arcsin(np.sqrt(np.clip((1-d)/(r*r),0,1)));return 2/np.pi*(d/np.sqrt(1-r*r)*np.arctan(np.sqrt(1-r*r)*np.tan(theta))+np.pi/2-theta)
@lru_cache(None)
def av(p,n,b,eta):
 B=b/10;v,err=quad(lambda r: 2*r/RI**2*angular(r,(1-r**(2*p-2)+B*B*(1-r**(2*n-2)))/eta),0,RI,epsabs=2e-10,epsrel=2e-10,limit=250);return 100*v,100*err

def status(e,folder,p,n,s,b):return (read(e,folder,p,n,s,b).status.to_numpy()==1).astype(int)
rows=[];reps=[];rules=[];refs=[]
for e,eta in E.items():
 x,y,u,w=np.loadtxt(D/f'starts_eta{e}.txt').T;r2=x*x+y*y;r=np.sqrt(r2);vr=(x*u+y*w)/r;vt=(x*w-y*u)/r;kin=vr**2+(1-r2)*vt**2
 for p,n in pairs:
  for s,sc in enumerate(scales):
   base=status(e,'rf128',p,n,s,0);base64=status(e,'rf64',p,n,s,0);g=G*sc;k=pred[p,n,sc];base_av=av(p,n,0,eta)[0];base_prot=1-r**(2*p-2)>kin;sub=[]
   for b in range(16):
    B=b/10;ok=status(e,'rf128',p,n,s,b);ok64=status(e,'rf64',p,n,s,b);diff=ok-base;gain,lo,hi=ci(diff);ret,rl,rh=ci(ok);P,err=av(p,n,b,eta);prot=1-r**(2*p-2)+B*B*(1-r**(2*n-2))>kin;assert np.all(prot|~base_prot)
    row=dict(p=p,n=n,eta=eta,scale=sc,beta=B,chi_max=g*(p-1+B*(n-1)),rule_selected=b==k,retention_pct=ret,retention_lo=rl,retention_hi=rh,baseline_pct=100*base.mean(),gain_pp=gain,gain_lo=lo,gain_hi=hi,protected_quad_pct=P,protected_quad_error_pp=err,gain_protected_pp=P-base_av,protected_sample_pct=100*prot.mean(),protected_but_exit=int((prot&~ok.astype(bool)).sum()),accessible_but_survive=int((~prot&ok.astype(bool)).sum()),rescued=int((diff==1).sum()),lost=int((diff==-1).sum()),initial_outside=int((read(e,'rf128',p,n,s,b).status==2).sum()),retention64_pct=100*ok64.mean(),step_diff_pp=100*(ok-ok64).mean(),step_gain_diff_pp=100*(diff-(ok64-base64)).mean(),step_fate_disagree=int((ok!=ok64).sum()));rows.append(row);sub.append(row)
    for i,arr in enumerate(diff.reshape(8,64)):reps.append(dict(p=p,n=n,eta=eta,scale=sc,beta=B,scramble=i,gain_pp=100*arr.mean(),retention_pct=100*ok.reshape(8,64)[i].mean()))
   best=max(sub,key=lambda x:x['retention_pct']);bestval=best['retention_pct'];chosen=sub[k];ties=[x['beta'] for x in sub if x['retention_pct']==bestval];optimal=int(round(best['beta']*10));rb=status(e,'rf128',p,n,s,k);ob=status(e,'rf128',p,n,s,optimal);_,difl,difh=ci(rb-ob)
   rules.append(dict(p=p,n=n,eta=eta,scale=sc,beta_pred=k/10,chi_pred=chosen['chi_max'],beta_grid_best=best['beta'],all_grid_ties=';'.join(map(str,ties)),upper_grid_max=1.5 in ties,baseline_pct=chosen['baseline_pct'],retention_pred_pct=chosen['retention_pct'],gain_pred_pp=chosen['gain_pp'],gain_pred_lo=chosen['gain_lo'],gain_pred_hi=chosen['gain_hi'],best_retention_pct=bestval,best_gain_pp=best['gain_pp'],regret_pp=bestval-chosen['retention_pct'],pred_minus_grid_lo=difl,pred_minus_grid_hi=difh,gain_beta07_pp=sub[7]['gain_pp'],gain_beta15_pp=sub[15]['gain_pp'],predicted_protected_gain_pp=chosen['gain_protected_pp'],pred_step_diff_pp=chosen['step_diff_pp'],pred_step_gain_diff_pp=chosen['step_gain_diff_pp']))
   for b in sorted({0,k,15}):
    a=status(e,'rf128',p,n,s,b);rr=status(e,'dop64',p,n,s,b);refs.append(dict(p=p,n=n,eta=eta,scale=sc,beta=b/10,y128_pct=100*a.mean(),dop64_pct=100*rr.mean(),net_pp=100*(rr-a).mean(),disagreement=int((a!=rr).sum())))
a=pd.DataFrame(rows);rule=pd.DataFrame(rules);ref=pd.DataFrame(refs);a.to_csv(D/'scan_summary.csv',index=False);rule.to_csv(D/'frozen_rule_results.csv',index=False);ref.to_csv(D/'independent_stepping.csv',index=False);pd.DataFrame(reps).to_csv(D/'replicates.csv',index=False)
metrics=dict(cells=len(a),rules=len(rule),ref_nominal=len(ref),ref_unique=sum(1 for _ in D.glob('eta*/dop64/*.csv')),unique_per_step=sum(1 for _ in D.glob('eta*/rf128/*.csv')),mean_regret_pp=rule.regret_pp.mean(),max_regret_pp=rule.regret_pp.max(),mean_gain_pred_pp=rule.gain_pred_pp.mean(),mean_gain_grid_pp=rule.best_gain_pp.mean(),mean_gain_beta07_pp=rule.gain_beta07_pp.mean(),mean_gain_beta15_pp=rule.gain_beta15_pp.mean(),n_pred_within_1pp=int((rule.regret_pp<=1).sum()),n_pred_within_2pp=int((rule.regret_pp<=2).sum()),n_pred_positive_ci=int((rule.gain_pred_lo>0).sum()),n_pred_negative_ci=int((rule.gain_pred_hi<0).sum()),n_pred_negative=int((rule.gain_pred_pp<0).sum()),n_pred_zero=int((rule.gain_pred_pp==0).sum()),max_step_abs_pp=a.step_diff_pp.abs().max(),max_step_gain_abs_pp=a.step_gain_diff_pp.abs().max(),max_dop_abs_pp=ref.net_pp.abs().max(),upper_boundary_grid_max=int(rule.upper_grid_max.sum()))
(D/'metrics.json').write_text(json.dumps(metrics,indent=2)); print(json.dumps(metrics,indent=2));print(rule.to_string(index=False))
plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'svg.fonttype':'none','savefig.dpi':240})
colors=['#0072B2','#009E73','#D55E00'];marks=['o','s','^']
def save(fig,name):
 for ext in ['pdf','svg','png']:fig.savefig(F/f'{name}.{ext}',bbox_inches='tight',pad_inches=.08)
 plt.close(fig)
fig,axs=plt.subplots(2,3,figsize=(10,5.8),sharex=True,layout='constrained')
for i,eta in enumerate(E.values()):
 for j,(p,n) in enumerate(pairs):
  ax=axs[i,j];z=a[(a.eta==eta)&(a.p==p)&(a.n==n)];ax.axhline(0,color='.5',lw=.8)
  for k,sc in enumerate(scales):
   v=z[z.scale==sc];x=v.beta.to_numpy();y=v.gain_pp.to_numpy();ax.plot(x,y,color=colors[k],marker=marks[k],ms=3,label=f'×{sc:g}');ax.fill_between(x,v.gain_lo.to_numpy(),v.gain_hi.to_numpy(),color=colors[k],alpha=.10);r=v[v.rule_selected];ax.scatter(r.beta,r.gain_pp,marker='*',s=115,facecolor=colors[k],edgecolor='black',linewidth=.65,zorder=6)
  ax.set_title(f'({chr(97+i*3+j)}) ({p},{n}), η={eta:g}',loc='left');ax.grid(axis='y',color='.92');ax.set_xticks([0,.5,1,1.5]);
  if i==1:ax.set_xlabel('Field ratio β')
  if j==0:ax.set_ylabel('RF retention gain (pp)')
axs[0,0].legend(frameon=False,fontsize=8,title='Leading scale');fig.suptitle('External test: frozen gradient rule (stars), pointwise 95% intervals');save(fig,'Fig01_external_gain_curves')
fig,axs=plt.subplots(1,2,figsize=(10,5.8),layout='constrained',gridspec_kw={'width_ratios':[1.25,1]});y=np.arange(len(rule));x=rule.gain_pred_pp;axs[0].errorbar(x,y,xerr=[x-rule.gain_pred_lo,rule.gain_pred_hi-x],fmt='o',ms=4,capsize=2,color=colors[0],label='Frozen rule');axs[0].scatter(rule.best_gain_pp,y,marker='x',s=30,color=colors[2],label='Same-grid maximum');axs[0].axvline(0,color='.5',lw=.8);axs[0].set_yticks(y,[f'η={r.eta:g} ({r.p},{r.n}) ×{r.scale:g}' for r in rule.itertuples()]);axs[0].invert_yaxis();axs[0].set_xlabel('RF retention gain (pp)');axs[0].legend(frameon=False);axs[0].grid(axis='x',color='.93');axs[1].barh(y,rule.regret_pp,color=[colors[0] if v<=2 else colors[2] for v in rule.regret_pp]);axs[1].set_yticks(y,[]);axs[1].invert_yaxis();axs[1].axvline(2,color='.4',ls='--',lw=.8);axs[1].set_xlabel('Gap to same-grid maximum (pp)');axs[1].grid(axis='x',color='.93');save(fig,'Fig02_rule_accuracy')
fig,axs=plt.subplots(1,2,figsize=(9,4),layout='constrained');
for i,eta in enumerate(E.values()):
 z=a[(a.eta==eta)&(a.beta>0)];axs[0].scatter(z.chi_max,z.gain_pp,s=13,alpha=.7,color=colors[i],label=f'η={eta:g}');axs[1].scatter(z.gain_protected_pp,z.gain_pp,s=13,alpha=.7,color=colors[i],label=f'η={eta:g}')
for ax in axs:ax.axhline(0,color='.45',lw=.8);ax.legend(frameon=False)
axs[0].axvline(CHI,color='.35',ls='--',lw=1,label='Frozen threshold');axs[0].set(xlabel='Aperture gradient χ',ylabel='RF retention gain (pp)',title='(a) Diagnostic gradient');axs[1].set(xlabel='Averaged protected-fraction gain (pp)',ylabel='RF retention gain (pp)',title='(b) Average vs full RF');save(fig,'Fig03_theory_limits')
fig,axs=plt.subplots(1,2,figsize=(8,3.8),layout='constrained');axs[0].scatter(a.chi_max,a.step_diff_pp,s=13,alpha=.65,color=colors[0]);axs[0].axhline(0,color='.45',lw=.8);axs[0].set(xlabel='Aperture gradient χ',ylabel='Y128 − Y64 (pp)',title='(a) Step refinement');axs[1].scatter(ref.y128_pct,ref.dop64_pct,s=20,color=colors[1]);axs[1].plot([0,100],[0,100],ls='--',color='.4',lw=.8);axs[1].set(xlabel='Yoshida 128 retention (%)',ylabel='DOP853 tableau 64 (%)',title='(b) Independent stepping');save(fig,'Fig04_numerical_validation')
