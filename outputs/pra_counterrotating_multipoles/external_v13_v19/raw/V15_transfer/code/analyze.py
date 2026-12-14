from pathlib import Path
import numpy as np,pandas as pd
from scipy.sparse import csr_matrix
from scipy.stats import t as student
from time import perf_counter
D=Path(__file__).resolve().parents[1]/'data'
T=np.loadtxt(D/'snapshot_times.txt',int); check=np.array([0,1,2,4,8,16,32,64,128,256,512,1000]); ti={x:i for i,x in enumerate(T)}
import os
TRAIN=os.environ.get('V15_TRAIN','train256')
jobs={int(s.split()[0]):float(s.split()[1]) for s in (D/'jobs.txt').read_text().splitlines()}
names={3:'(2,7)',5:'(2,9)',78:'Rotating 6',102:'FEM R',103:'FEM S',131:'(2,8)',147:'Mixed',167:'Standing 2'}
def read(name,id):
 c=pd.read_csv(D/name/f'{id}.csv'); x=np.fromfile(D/name/f'{id}.bin',dtype='<f4').reshape(len(c),len(T),4); live=np.isfinite(x[:,:,0]); expected=((c.exit_rf.values[:,None]>T[None,:]) | ((c.status.values[:,None]==1)&(T[None,:]==1000))); mismatch=live!=expected; assert np.all(np.abs(c.exit_rf.values[:,None]-T[None,:])[mismatch]<=0.00051), (id,name,np.sum(mismatch));
 if mismatch.any(): print('rounded CSV exit at snapshot:',name,id,int(mismatch.sum()),flush=True);
 assert not (c.status==3).any(); return c,x,live

def weights(s):
 r2=(s[:,:2]**2).sum(1)/.9375**2;e=(s[:,2:]**2).sum(1);theta=np.arctan2(s[:,1],s[:,0]);dot=(s[:,:2]*s[:,2:]).sum(1)/(np.sqrt((s[:,:2]**2).sum(1)*e)+1e-14)
 return {'uniform':np.ones(len(s)),'cold':np.exp(-3*e),'hot':np.exp(3*(e-1)),'outer':np.exp(3*(r2-1)),'outer_hot':np.exp(3*(r2+e-2)),'directional':(1+.8*np.cos(theta))*(1+.5*dot)}
Wtr=weights(np.loadtxt(D/'starts_train.txt'));Wte=weights(np.loadtxt(D/'starts_test.txt')); labels=list(Wtr)

def features(x,g,mode):
 if mode=='cart':return x/np.array([1,1,g,g])
 r=np.hypot(x[...,0],x[...,1]);a=np.arctan2(x[...,1],x[...,0]);u=(x[...,0]*x[...,2]+x[...,1]*x[...,3])/np.maximum(r,1e-12)/g;v=(x[...,0]*x[...,3]-x[...,1]*x[...,2])/np.maximum(r,1e-12)/g
 if mode=='rad':return np.stack([r,u,v],-1)
 return np.stack([r,u,v,a],-1)
def bins(tr,te,g,mode,b):
 a=features(tr,g,mode); z=features(te,g,mode); valid=np.isfinite(a[...,0]); edges=np.nanquantile(a[valid],np.arange(1,b)/b,axis=0); dim=a.shape[-1]; N=b**dim
 def enc(f):
  mask=np.isfinite(f[...,0]); out=np.zeros(mask.shape,dtype=np.int32)
  for i in range(dim):out=out*b+np.searchsorted(edges[:,i],f[...,i],side='right')
  out[~mask]=-1;return out
 return enc(a),enc(z),N

def matrix(a,b,N):
 a=a.ravel();b=b.ravel();sel=a>=0;a=a[sel];b=b[sel];b=np.where(b<0,N,b); counts=np.bincount(a,minlength=N); # dead=N, unsupported=N+1
 M=csr_matrix((1/counts[a],(a,b)),shape=(N+2,N+2)); missing=np.flatnonzero(counts==0); M+=csr_matrix((np.ones(len(missing)+2),(np.r_[missing,N,N+1],np.r_[np.full(len(missing),N+1),N,N+1])),shape=M.shape); assert np.max(np.abs(np.asarray(M.sum(axis=1)).ravel()-1))<1e-10
 return M,counts

def initial(a,N):
 v=np.stack([np.bincount(np.where(a<0,N,a),weights=w,minlength=N+2)/w.sum() for w in Wte.values()]);return v

def truecurve(live,w):return (w@live[:,[ti[x] for x in check]])/w.sum()
def weighted_rows(id,method,v,unk,truth,meta=None):
 for i,l in enumerate(labels):
  for j,k in enumerate(check):yield dict(id=id,field=names[id],distribution=l,method=method,rf=int(k),prediction=float(v[i,j]),unknown=float(unk[i,j]),truth=float(truth[i,j]),**(meta or {}))
def unpack(v,N):return v[:,:N].sum(1),v[:,N+1]
if __name__=='__main__':
 rows=[];haz=[];con=[];timing=[];bounds=[]
 for id,g in jobs.items():
  c,tr,L=read(TRAIN,id); c2,te,L2=read('test256',id); c1,te1,L1=read('test128',id)
  truth=np.stack([truecurve(L2,w) for w in Wte.values()]);truth128=np.stack([truecurve(L1,w) for w in Wte.values()]);train=np.stack([truecurve(L,w) for w in Wtr.values()]);
  for i,l in enumerate(labels):
   con.append(dict(id=id,field=names[id],distribution=l,rf128=truth128[i,-1],rf256=truth[i,-1],delta_pp=100*(truth128[i,-1]-truth[i,-1]),fate_agreement=np.average(L1[:,-1]==L2[:,-1],weights=Wte[l])))
   # independent scrambled-block ratio estimates: approximate t interval for independent sample means
   a=np.array([np.average(L[k:k+512,-1],weights=Wtr[l][k:k+512]) for k in range(0,4096,512)]);b=np.array([np.average(L2[k:k+256,-1],weights=Wte[l][k:k+256]) for k in range(0,2048,256)])
   se=np.sqrt(a.var(ddof=1)/8+b.var(ddof=1)/8); df=(a.var(ddof=1)/8+b.var(ddof=1)/8)**2/((a.var(ddof=1)/8)**2/7+(b.var(ddof=1)/8)**2/7) if se else 14
   delta=a.mean()-b.mean();half=student.ppf(.975,df)*se; bounds.append(dict(id=id,field=names[id],distribution=l,train_ess=Wtr[l].sum()**2/(Wtr[l]@Wtr[l]),test_ess=Wte[l].sum()**2/(Wte[l]@Wte[l]),difference_block_pp=100*delta,lo_pp=100*(delta-half),hi_pp=100*(delta+half)))
  rows.extend(weighted_rows(id,'importance',train,np.zeros_like(train),truth))
  rows.extend(weighted_rows(id,'unweighted_baseline',np.tile(train[0],(len(labels),1)),np.zeros_like(train),truth))
  for mode in ['cart','rad','polar']:
   for b in [4,6,8]:
    t0=perf_counter();A,B,N=bins(tr,te,g,mode,b);m0=initial(B[:,0],N); pairs=[(i,i+1) for i in range(32)]+[(i,i+1) for i in [64,128,256,512]]; ix=[ti[i] for i,j in pairs];iy=[ti[j] for i,j in pairs]; M,cnt=matrix(A[:,ix],A[:,iy],N); v=m0.copy();pred=[];unk=[];p,u=unpack(v,N);pred.append(p);unk.append(u); j=1
    for k in range(1,1001):
     v=v@M
     if k==check[j]:
      p,u=unpack(v,N);pred.append(p);unk.append(u);j+=1
      if j==len(check):break
    rows.extend(weighted_rows(id,f'stationary_{mode}{b}',np.array(pred).T,np.array(unk).T,truth,{'cells':N,'occupied':int((cnt>0).sum())}));
    # age-dependent checkpoint transition, not same operator at every interval
    v=m0.copy();pred=[];unk=[];p,u=unpack(v,N);pred.append(p);unk.append(u)
    for k,l in zip(check[:-1],check[1:]):
     Mk,_=matrix(A[:,ti[k]],A[:,ti[l]],N); v=v@Mk;p,u=unpack(v,N);pred.append(p);unk.append(u)
    rows.extend(weighted_rows(id,f'age_{mode}{b}',np.array(pred).T,np.array(unk).T,truth,{'cells':N,'occupied':int((cnt>0).sum())}));
    # compare one-step hazard early vs late at same coarse state. only common supported cells.
    def hazard(pairs):
     a=A[:,[ti[i] for i,j in pairs]].ravel(); dest=A[:,[ti[j] for i,j in pairs]].ravel();sel=a>=0;a=a[sel];dest=dest[sel];c=np.bincount(a,minlength=N);d=np.bincount(a,weights=dest<0,minlength=N);return c,d/np.maximum(c,1)
    c0,h0=hazard([(i,i+1) for i in range(8)]);c1,h1=hazard([(i,i+1) for i in [64,128,256,512]]);sel=(c0>=30)&(c1>=30);w=np.minimum(c0,c1)[sel];haz.append(dict(id=id,field=names[id],mode=mode,b=b,common_cells=int(sel.sum()),weighted_abs_hazard_gap_pp=100*np.average(abs(h0[sel]-h1[sel]),weights=w) if len(w) else np.nan)); timing.append(dict(id=id,mode=mode,b=b,seconds=perf_counter()-t0))
  # Preserve immutable injection-bin labels as memory in an age-dependent transition.
  # Also estimate a conditional survival kernel directly on launch bins, without propagating phase cells.
  def launch_features(s):
   r2=(s[:,:2]**2).sum(1)/.9375**2;e=(s[:,2:]**2).sum(1);a=np.arctan2(s[:,1],s[:,0]);b=np.arctan2(s[:,3],s[:,2])-a;return np.c_[r2,e,(a%(2*np.pi))/(2*np.pi),(b%(2*np.pi))/(2*np.pi)]
  la=launch_features(np.loadtxt(D/'starts_train.txt'));lb=launch_features(np.loadtxt(D/'starts_test.txt'))
  def launch_encode(x,b,dim):
   idx=np.minimum(b-1,np.maximum(0,(x[:,:dim]*b).astype(int)));return np.ravel_multi_index(idx.T,(b,)*dim)
  for dim in [2,4]:
   for b in [4,6,8]:
    ai=launch_encode(la,b,dim);bi=launch_encode(lb,b,dim);N=b**dim;cnt=np.bincount(ai,minlength=N);known=cnt>0;target=np.stack([np.bincount(bi,weights=w,minlength=N)/w.sum() for w in Wte.values()]);p=np.stack([target[:,known]@(np.bincount(ai,weights=L[:,ti[k]],minlength=N)[known]/cnt[known]) for k in check],1);u=np.repeat(target[:,~known].sum(1)[:,None],len(check),axis=1);rows.extend(weighted_rows(id,f'initial_bins_{dim}d_{b}',p,u,truth,{'cells':N,'occupied':int(known.sum())}))
  for b0 in [2,4]:
   A,B,N=bins(tr,te,g,'rad',4);ai=launch_encode(la,b0,2);bi=launch_encode(lb,b0,2);A=np.where(A>=0,A+N*ai[:,None],-1);B=np.where(B>=0,B+N*bi[:,None],-1);N*=b0**2;v=initial(B[:,0],N);pred=[];unk=[];p,u=unpack(v,N);pred.append(p);unk.append(u)
   for k,l in zip(check[:-1],check[1:]):
    Mk,_=matrix(A[:,ti[k]],A[:,ti[l]],N);v=v@Mk;p,u=unpack(v,N);pred.append(p);unk.append(u)
   rows.extend(weighted_rows(id,f'age_memory_rad4_launch{b0}',np.array(pred).T,np.array(unk).T,truth,{'cells':N}))
  print(id,flush=True)
 pd.DataFrame(rows).to_csv(D/'predictions.csv',index=False);pd.DataFrame(haz).to_csv(D/'hazard_diagnostics.csv',index=False);pd.DataFrame(con).to_csv(D/'convergence.csv',index=False);pd.DataFrame(bounds).to_csv(D/'importance_intervals.csv',index=False);pd.DataFrame(timing).to_csv(D/'operator_timing.csv',index=False)
 p=pd.DataFrame(rows);p['abs_error_pp']=100*abs(p.prediction-p.truth);p['unknown_pp']=100*p.unknown;p['interval_distance_pp']=100*np.maximum(0,np.maximum(p.prediction-p.truth,p.truth-p.prediction-p.unknown));m=p[p.rf==1000].groupby('method').agg(mae_pp=('abs_error_pp','mean'),max_error_pp=('abs_error_pp','max'),unknown_pp=('unknown_pp','mean'),interval_distance_pp=('interval_distance_pp','mean')).sort_values('mae_pp');m.to_csv(D/'metrics.csv'); print(m.to_string())
