import json,numpy as np,pandas as pd
from scipy.stats import t
from pathlib import Path
P=Path(__file__).resolve().parents[1];D=P/'data';rows=json.loads((D/'protocol.json').read_text())['rows'];hist=pd.read_csv(P/'provenance/final_summary.csv').set_index('id');mix=pd.read_csv(P/'provenance/mixed_slow_summary.csv').set_index('id');focus=json.loads((D/'focus_protocol.json').read_text())['ids'];basecols=['V10slow','ellipse_chi','ellipse_floq','ellipse_only'];highcols=['O3_chi','O3_floq','O3_only','O4_chi','O4_floq','O4_only'];cols=basecols+highcols

def rfpath(r):
 i=r['id'];s=r['source'];return D/(f'rf_history/{i}.csv' if s=='history' else f'rf_mixed/{r["old_id"]}.csv' if s=='mixed' else f'rf128/{i}.csv' if (D/f'rf128/{i}.csv').exists() else f'rf64/{i}.csv')
def run(r,focus=False):
 i=r['id'];s=r['source'];y0=pd.read_csv(D/f'focus_rf128/{i}.csv' if focus else rfpath(r));a=pd.read_csv(D/f'focus_slow/{i}.csv' if focus else D/f'slow_{s}/{i}.csv');b=pd.read_csv(D/f'focus_higher/{i}.csv' if focus else D/f'higher_{s}/{i}.csv');assert len(y0)==len(a)==len(b) and np.array_equal(a.id,y0.id) and np.array_equal(b.id,y0.id);assert not (y0.status==3).any();y=(y0.status==1).to_numpy();assert len(y)%8==0;blocks=16 if focus else 8;d={k:r[k] for k in ['id','source','label','category']};d.update(rf=100*y.mean(),N=len(y),rf_ci_half=100*t.ppf(.975,blocks-1)*y.reshape(blocks,-1).mean(1).std(ddof=1)/np.sqrt(blocks),inv3=b.inv3.sum(),inv4=b.inv4.sum());preds={}
 for c in cols:
  x=(a if c in basecols else b)[c].to_numpy();preds[c]=x
 # pre-specified transparent numerical fallback for indeterminate predictions, NOT new physical criterion
 for c in ['O3_chi','O4_chi','O3_floq','O4_floq']:
  base=preds['ellipse_chi' if c.endswith('chi') else 'ellipse_floq'];preds[c+'_fallback']=np.where(preds[c]<0,base,preds[c])
 for c,x in preds.items():
  lo=100*np.mean(x==1);hi=100*np.mean(x!=0);mid=(lo+hi)/2;rf=d['rf'];d.update({c:lo,c+'_upper':hi,c+'_mid':mid,c+'_err':mid-rf,c+'_minerr':max(lo-rf,rf-hi,0),c+'_maxerr':max(abs(lo-rf),abs(hi-rf)),c+'_unknown':hi-lo,c+'_acc_lower':100*np.mean((x==y)&(x>=0)),c+'_acc_upper':100*np.mean((x==y)|(x<0))})
  if np.all(x>=0):
   delta=(x-y.astype(int)).reshape(blocks,-1).mean(1);d[c+'_paired_ci_half']=100*t.ppf(.975,blocks-1)*delta.std(ddof=1)/np.sqrt(blocks)
 if not focus:
  d['V10published']=hist.loc[i,'hybrid'] if s=='history' else mix.loc[r['old_id'],'slowfull'] if s=='mixed' else d['V10slow'];d['V10published_err']=d['V10published']-d['rf']
 return d
f=pd.DataFrame([run(r) for r in rows]);f.to_csv(D/'final_summary.csv',index=False);g=pd.DataFrame([run(rows[i],True) for i in focus]);g.to_csv(D/'focus_summary.csv',index=False)
metrics=[]
for name,df in [('all',f),('V10 historical',f[f.source!='new']),*f.groupby('source'),('new nonquadrupole',f[(f.source=='new')&(f.category!='new_quad')]),('new quadrupole',f[f.category=='new_quad']),('focus independent',g)]:
 for c in cols+['O3_chi_fallback','O4_chi_fallback','O3_floq_fallback','O4_floq_fallback']:
  metrics.append(dict(group=name,model=c,cases=len(df),MAE_mid_pp=df[c+'_err'].abs().mean(),MAE_min_pp=df[c+'_minerr'].mean(),MAE_max_pp=df[c+'_maxerr'].mean(),mean_unknown_pp=df[c+'_unknown'].mean(),worst_mid_pp=df[c+'_err'].abs().max(),within5_guaranteed=int((df[c+'_maxerr']<=5).sum()),accuracy_lower_pp=df[c+'_acc_lower'].mean(),accuracy_upper_pp=df[c+'_acc_upper'].mean()))
m=pd.DataFrame(metrics);m.to_csv(D/'metrics.csv',index=False);print(m[m.model.isin(['V10slow','ellipse_chi','ellipse_floq','O3_chi','O4_chi','O3_chi_fallback','O4_chi_fallback','O4_floq_fallback'])][['group','model','MAE_mid_pp','MAE_max_pp','mean_unknown_pp','worst_mid_pp']].round(3).to_string(index=False));print('\nFOCUS\n',g[['label','rf','V10slow','ellipse_chi','O3_chi_fallback','O4_chi_fallback','O4_floq_fallback']].round(3).to_string(index=False));
controls=[]
for r in rows[130:]:
 i=r['id'];p=D/f'rf128/{i}.csv';
 if not p.exists():continue
 a=pd.read_csv(D/f'rf64/{i}.csv').status==1;b=pd.read_csv(p).status==1;c=pd.read_csv(D/f'rf_dop/{i}.csv').status==1;d=dict(id=i,label=r['label'],rf64=100*a.mean(),rf128=100*b.mean(),dop32=100*c.mean(),fate64_128=100*np.mean(a!=b),fate_dop_128=100*np.mean(c!=b));
 for x,sub in [(basecols,'slow'),(highcols,'higher')]:
  s=pd.read_csv(D/f'{sub}_new/{i}.csv');t0=pd.read_csv(D/f'{sub}_control/{i}.csv');
  for k in x:d[k+'_step_delta_pp']=100*((t0[k]==1).mean()-(s[k]==1).mean());d[k+'_step_fate_pp']=100*np.mean(t0[k]!=s[k])
 controls.append(d)
pd.DataFrame(controls).to_csv(D/'convergence.csv',index=False)
cf=[]
for i in focus:
 a=pd.read_csv(D/f'focus_rf64/{i}.csv').status==1;b=pd.read_csv(D/f'focus_rf128/{i}.csv').status==1;cf.append(dict(id=i,rf64=100*a.mean(),rf128=100*b.mean(),fate=100*np.mean(a!=b)))
pd.DataFrame(cf).to_csv(D/'focus_convergence.csv',index=False)
print('max RF step delta',max(abs(d['rf64']-d['rf128']) for d in controls),'max DOP delta',max(abs(d['dop32']-d['rf128']) for d in controls))
