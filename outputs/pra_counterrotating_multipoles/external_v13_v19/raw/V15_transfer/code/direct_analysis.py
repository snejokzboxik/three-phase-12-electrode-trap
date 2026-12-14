from pathlib import Path
import numpy as np,pandas as pd
from scipy.stats import t
D=Path(__file__).resolve().parents[1]/'data'; T=np.loadtxt(D/'snapshot_times.txt',int); check=[0,1,2,4,8,16,32,64,128,256,512,1000]
names={3:'(2,7)',5:'(2,9)',78:'Rotating 6',102:'FEM R',103:'FEM S',131:'(2,8)',147:'Mixed',167:'Standing 2'}
def read(name,id):
 c=pd.read_csv(D/name/f'{id}.csv'); assert not (c.status==3).any(); x=np.fromfile(D/name/f'{id}.bin',dtype='<f4').reshape(len(c),len(T),4); return np.isfinite(x[:,[np.where(T==k)[0][0] for k in check],0])
def features(s):
 r2=(s[:,:2]**2).sum(1)/.9375**2;e=(s[:,2:]**2).sum(1);a=np.arctan2(s[:,1],s[:,0]);b=np.arctan2(s[:,3],s[:,2])-a;return np.c_[r2,e,(a%(2*np.pi))/(2*np.pi),(b%(2*np.pi))/(2*np.pi)]
a=features(np.loadtxt(D/'starts_train.txt')); r,e=a[:,0],a[:,1]; ww={'cold':np.exp(-3*e),'outer_hot':np.exp(3*(r+e-2)),'hard_ring':((r>=.65)&(e>=.65)).astype(float)}
def encode(x,b,dim):
 idx=np.minimum(b-1,np.maximum(0,(x[:,:dim]*b).astype(int))); return np.ravel_multi_index(idx.T,(b,)*dim)
rows=[];ci=[]
for id,name in names.items():
 L=read('train256',id)
 for dist,w in ww.items():
  B=read('direct_'+dist,id); b=features(np.loadtxt(D/f'starts_direct_{dist}.txt')); truth=B.mean(0); p=w@L/w.sum();
  for method,pr,unk in [('importance',p,np.zeros(len(check))),('unweighted_baseline',L.mean(0),np.zeros(len(check)))]+[]:
   for k,h in enumerate(check): rows.append(dict(id=id,field=name,distribution=dist,method=method,rf=h,prediction=pr[k],unknown=unk[k],truth=truth[k]))
  for dim in [2,4]:
   for n in [4,6,8]:
    ai=encode(a,n,dim);bi=encode(b,n,dim);N=n**dim;cnt=np.bincount(ai,minlength=N);target=np.bincount(bi,minlength=N)/len(b);known=cnt>0;pr=np.array([np.sum(target[known]*np.bincount(ai,weights=L[:,k],minlength=N)[known]/cnt[known]) for k in range(len(check))]);unk=target[~known].sum();
    for k,h in enumerate(check): rows.append(dict(id=id,field=name,distribution=dist,method=f'initial_bins_{dim}d_{n}',rf=h,prediction=pr[k],unknown=unk,truth=truth[k]))
  ta=np.array([np.average(L[k:k+512,-1],weights=w[k:k+512]) for k in range(0,4096,512)]); tb=B[:,-1].reshape(8,128).mean(1); v1=ta.var(ddof=1)/8;v2=tb.var(ddof=1)/8; se=np.sqrt(v1+v2);df=(v1+v2)**2/(v1*v1/7+v2*v2/7) if se else 14; d=ta.mean()-tb.mean();h=t.ppf(.975,df)*se;ci.append(dict(id=id,field=name,distribution=dist,ess=w.sum()**2/(w@w),difference_block_pp=100*d,lo_pp=100*(d-h),hi_pp=100*(d+h)))
p=pd.DataFrame(rows);p.to_csv(D/'direct_predictions.csv',index=False);pd.DataFrame(ci).to_csv(D/'direct_intervals.csv',index=False);p['abs_error_pp']=100*abs(p.prediction-p.truth);p['unknown_pp']=100*p.unknown;p['interval_distance_pp']=100*np.maximum(0,np.maximum(p.prediction-p.truth,p.truth-p.prediction-p.unknown));m=p[p.rf==1000].groupby('method').agg(mae_pp=('abs_error_pp','mean'),max_error_pp=('abs_error_pp','max'),unknown_pp=('unknown_pp','mean'),interval_distance_pp=('interval_distance_pp','mean')).sort_values('mae_pp');m.to_csv(D/'direct_metrics.csv');print(m.to_string());print(p[(p.rf==1000)&(p.method=='importance')][['field','distribution','prediction','truth','abs_error_pp']].to_string(index=False))
