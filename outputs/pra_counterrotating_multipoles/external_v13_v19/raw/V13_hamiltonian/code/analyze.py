import re,json,hashlib
from pathlib import Path
import numpy as np,pandas as pd
from scipy.stats import t
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
D=Path(__file__).resolve().parents[1]/'data'; F=D.parent/'figures';F.mkdir(exist_ok=True)
labels={3:'(2,7)',5:'(2,9)',131:'(2,8)'}
pat=re.compile(r'(\d+)_N(\d+)_o(\d+)_s(\d+)_m(\d+)_e([\d.]+)_T(\d+)\.csv')
rows=[]; paired=[]
for p in sorted(D.glob('*_N*_o*_s*_m*_e*_T*.csv')):
 m=pat.fullmatch(p.name);i,N,off,steps,order=map(int,m.groups()[:5]);eps=float(m.group(6));T=int(m.group(7));a=pd.read_csv(p);assert len(a)==N and np.array_equal(a.id,np.arange(off,off+N));
 if eps==1:b=pd.read_csv(D/f'reference_{i}.csv').iloc[off:off+N].reset_index(drop=True);ref='V11 focus RF128 (continuous Hermite event)'
 else:b=pd.read_csv(D/f'ref_N{N}_o{off}_s128_e{eps:g}'/f'{i}.csv');ref='new RF128 (continuous Hermite event)'
 assert len(b)==N
 ok=(a.status==1).to_numpy();rr=(b.status==1).to_numpy();u=(a.status==3).to_numpy();diff=100*(ok.astype(float)-rr.astype(float));blk=diff.reshape(-1,128).mean(axis=1);ci=t.ppf(.975,len(blk)-1)*blk.std(ddof=1)/np.sqrt(len(blk)) if len(blk)>1 and not u.any() else np.nan
 rows.append(dict(id=i,pair=labels[i],N=N,offset=off,steps=steps,map_order=order,epsilon=eps,T=T,rf=100*rr.mean(),model_lower=100*ok.mean(),model_upper=100*(ok|u).mean(),error_lower=diff.mean(),error_upper=100*((ok|u).astype(float)-rr.astype(float)).mean(),unknown=int(u.sum()),agreement_known=100*np.mean((ok==rr)&~u),paired_ci_half_pp=ci,reference=ref))
 if eps==1 and steps==8 and order==2 and N==512:
  x=b[(ok)&~rr].exit_rf;paired.append(dict(id=i,offset=off,false_retained=int(len(x)),false_lost=int((~ok&rr).sum()),median_RF_exit_false_retained=float(x.median()),false_retained_exit_lt10=int((x<10).sum()),false_retained_exit_gt100=int((x>100).sum())))
df=pd.DataFrame(rows);df.to_csv(D/'summary_all.csv',index=False);pd.DataFrame(paired).to_csv(D/'false_retention_diagnostics.csv',index=False)
strong=df.query('epsilon==1 and N==512 and steps==8 and map_order==2').sort_values(['id','offset']);strong.to_csv(D/'strong_holdout.csv',index=False)
agg=[];conv=[]
for i in labels:
 a0=pd.read_csv(D/f'{i}_N512_o0_s8_m2_e1_T1000.csv');a1=pd.read_csv(D/f'{i}_N512_o512_s8_m2_e1_T1000.csv');a=pd.concat([a0,a1]);b=pd.read_csv(D/f'reference_{i}.csv').iloc[:1024];x=(a.status==1).to_numpy();y=(b.status==1).to_numpy();d=100*(x.astype(float)-y.astype(float));s=d.reshape(-1,128).mean(axis=1);ci=t.ppf(.975,len(s)-1)*s.std(ddof=1)/np.sqrt(len(s));agg.append(dict(id=i,pair=labels[i],N=1024,rf=100*y.mean(),model=100*x.mean(),error_pp=d.mean(),lo=d.mean()-ci,hi=d.mean()+ci,agreement=100*(x==y).mean()))
 c=pd.read_csv(D/f'{i}_N256_o0_s16_m2_e1_T1000.csv');e=pd.read_csv(D/f'{i}_N256_o0_s32_m2_e1_T1000.csv');conv.append(dict(id=i,pair=labels[i],N=256,retained16=int((c.status==1).sum()),retained32=int((e.status==1).sum()),fate_mismatch=int((c.status!=e.status).sum()),median_exit_delta=float(np.median(abs(c.exit_rf-e.exit_rf))),max_exit_delta=float(max(abs(c.exit_rf-e.exit_rf)))))
pd.DataFrame(agg).to_csv(D/'strong_1024.csv',index=False);pd.DataFrame(conv).to_csv(D/'convergence.csv',index=False)
# Actual completed reduced integrations include repeated controls, not independent samples.
reference_new=sum(len(pd.read_csv(p)) for p in D.glob('ref_N*/*csv'));counts=dict(reduced_attempts=int(df.N.sum()),new_rf_attempts=int(reference_new),reused_rf_reference_records=3*2048,regimes_primary=3,completed_reduced_batches=len(df));(D/'counts.json').write_text(json.dumps(counts,indent=2));print(pd.DataFrame(agg).to_string(index=False));print(pd.DataFrame(conv).to_string(index=False));print(counts)
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':160})
def save(fig,n):
 for ext in ['png','svg']:fig.savefig(F/f'{n}.{ext}',bbox_inches='tight',dpi=180)
 plt.close(fig)
fig,ax=plt.subplots(figsize=(6.3,3.8));a=pd.DataFrame(agg).set_index('id').loc[[3,131,5]];x=np.arange(3);w=.34;ax.bar(x-w/2,a.rf,w,label='Full RF (reference)',color='#0072B2');ax.bar(x+w/2,a.model,w,label='V13, second-order normal form',color='#D55E00');ax.set(xticks=x,xticklabels=a.pair,ylabel='Retention at 1000 RF (%)',ylim=(0,100));ax.legend(frameon=False,loc='upper right');ax.set_title('Strong residual field: matched 1024 starts');save(fig,'Fig01_strong_field')
fig,ax=plt.subplots(figsize=(6.3,3.8));s=df.query('N==256 and offset==0 and steps==16 and map_order==2').sort_values('epsilon');
for i in [3,131,5]:
 u=s[s.id==i];ax.plot(u.epsilon,u.error_lower,marker='o',label=labels[i]);
ax.axhline(0,color='k',lw=.8);ax.set(xlabel='Residual-field multiplier ε',ylabel='V13 − RF retention (percentage points)',xticks=[0,.25,.5,1]);ax.legend(frameon=False);ax.set_title('Accuracy deteriorates with perturbation strength');save(fig,'Fig02_amplitude_limits')
fig,ax=plt.subplots(figsize=(6.3,3.8));p=pd.read_csv(D/'pushforward_residual.csv');
for i in [3,131,5]:
 for order in [1,2]:
  u=p[(p.id==i)&(p.order==order)].sort_values('epsilon');ax.loglog(u.epsilon,u.rms,'o--' if order==1 else 'o-',label=labels[i]+' map '+str(order));
ax.set(xlabel='Residual-field multiplier ε',ylabel='RMS local vector-field defect (scaled units)');ax.legend(frameon=False,ncol=2,fontsize=8);ax.set_title('Independent check of Lie-transform order');save(fig,'Fig03_local_residual')
