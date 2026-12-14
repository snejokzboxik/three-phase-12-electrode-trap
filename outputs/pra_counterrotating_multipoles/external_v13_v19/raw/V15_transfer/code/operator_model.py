"""Finite-memory open transfer model. Train once, query new injection samples at fixed field."""
from pathlib import Path
import argparse,json,time
import numpy as np,pandas as pd
from scipy.sparse import csr_matrix,save_npz,load_npz
from analyze import read,features,matrix,check,ti,names,D
M=D.parent/'operators'
B=4; N=B**3; G=B**2; SIZE=N*G

def params():
 out={}
 for line in (D/'jobs.txt').read_text().splitlines():
  a=line.split(); id=int(a[0]);g,e,phase=map(float,a[1:4]);n=int(a[4]);terms=[]
  for i in range(n):
   k=int(a[5+5*i]);f,gc,h,j=map(float,a[6+5*i:10+5*i]);terms.append((k,f,gc,h,j))
  out[id]=dict(g=g,e=e,phase=phase,terms=terms)
 return out

def launch_bins(s):
 r2=(s[:,:2]**2).sum(1)/.9375**2;e=(s[:,2:]**2).sum(1);return np.minimum(B-1,np.maximum(0,(B*r2).astype(int)))*B+np.minimum(B-1,np.maximum(0,(B*e).astype(int)))

def encode(x,g,edges,lab):
 f=features(x,g,'rad'); valid=np.isfinite(f[...,0]);out=np.zeros(valid.shape,dtype=np.int32)
 for i in range(3):out=out*B+np.searchsorted(edges[:,i],f[...,i],side='right')
 return np.where(valid,out+N*lab,-1)

def lab_starts(s,p):
 g,e,phase=p['g'],p['e'],p['phase'];z=s[:,0]+1j*s[:,1];v=g*np.sqrt(e)*(s[:,2]+1j*s[:,3]);d=np.zeros(len(z),complex);dd=d.copy();dt=d.copy();E=np.exp(1j*phase)
 for k,a,b,c,h in p['terms']:
  f=(a+1j*b)*E.conjugate();gc=(c+1j*h)*E;d+=(f+gc)*z**(k-1);dd+=(k-1)*(f+gc)*z**(k-2);dt+=1j*(gc-f)*z**(k-1)
 r=z+d.conj();u=v+(dd*v+dt).conj();x=np.c_[r.real,r.imag,u.real,u.imag].astype(np.float32);x[abs(r)>=1]=np.nan;return x

def train():
 M.mkdir(exist_ok=True);s=np.loadtxt(D/'starts_train.txt');lab=launch_bins(s);times=[]
 for id,p in params().items():
  start=time.perf_counter();_,x,L=read('train256',id);f=features(x,p['g'],'rad');edges=np.nanquantile(f[np.isfinite(f[...,0])],np.arange(1,B)/B,axis=0);A=encode(x,p['g'],edges,lab[:,None]);folder=M/str(id);folder.mkdir(exist_ok=True)
  for k,l in zip(check[:-1],check[1:]):
   mat,_=matrix(A[:,ti[k]],A[:,ti[l]],SIZE);save_npz(folder/f'{k}_{l}.npz',mat)
  (folder/'model.json').write_text(json.dumps(dict(field=id,**p,edges=edges.tolist(),checkpoints=check.tolist(),state_cells=SIZE,dead=SIZE,unknown=SIZE+1),indent=2));times.append(dict(id=id,train_s=time.perf_counter()-start))
 pd.DataFrame(times).to_csv(D/'operator_build_timing.csv',index=False)

def predict(id,s,weights=None):
 folder=M/str(id);p=json.loads((folder/'model.json').read_text());s=np.asarray(s);r=np.linalg.norm(s[:,:2],axis=1);v=np.linalg.norm(s[:,2:],axis=1)
 if np.any((r>.9375+1e-12)|(v>1+1e-12)):raise ValueError('new launch distribution exceeds training support')
 w=np.ones(len(s)) if weights is None else np.asarray(weights);assert np.all(w>=0) and w.sum()>0
 x=lab_starts(s,p);a=encode(x,p['g'],np.array(p['edges']),launch_bins(s));vec=np.bincount(np.where(a<0,SIZE,a),weights=w,minlength=SIZE+2)/w.sum();rows=[]
 def append(k):rows.append(dict(rf=int(k),survival=vec[:SIZE].sum(),dead=vec[SIZE],unknown=vec[SIZE+1],mass=vec.sum()))
 append(0)
 for k,l in zip(check[:-1],check[1:]):vec=vec@load_npz(folder/f'{k}_{l}.npz');append(l)
 return pd.DataFrame(rows)

def validate():
 rows=[];timing=[]
 for id,p in params().items():
  for dist in ['cold','outer_hot','hard_ring']:
   s=np.loadtxt(D/f'starts_direct_{dist}.txt');c,x,live=read('direct_'+dist,id);t=time.perf_counter();pr=predict(id,s);seconds=time.perf_counter()-t
   # independently verify the launch transformation and bins at t=0
   calc=lab_starts(s,p);actual=x[:,0,:];assert np.array_equal(np.isfinite(calc),np.isfinite(actual));assert np.nanmax(abs(calc-actual))<1e-6
   for j,k in enumerate(check):rows.append(dict(id=id,field=names[id],distribution=dist,method='age_memory_rad4_launch4',rf=k,prediction=pr.survival[j],unknown=pr.unknown[j],truth=live[:,ti[k]].mean(),mass=pr.mass[j]))
   timing.append(dict(id=id,distribution=dist,seconds=seconds))
 q=pd.DataFrame(rows);q.to_csv(D/'direct_memory_predictions.csv',index=False);pd.DataFrame(timing).to_csv(D/'operator_query_timing.csv',index=False)
 q=q[q.rf==1000];print('Direct memory MAE/max/unknown/interval miss pp',100*abs(q.prediction-q.truth).mean(),100*abs(q.prediction-q.truth).max(),100*q.unknown.mean(),100*np.maximum(0,np.maximum(q.prediction-q.truth,q.truth-q.prediction-q.unknown)).mean());print('mass error',abs(pd.DataFrame(rows).mass-1).max())
if __name__=='__main__':
 parser=argparse.ArgumentParser();parser.add_argument('action',choices=['train','validate','predict']);parser.add_argument('--field',type=int);parser.add_argument('--starts');parser.add_argument('--weights');parser.add_argument('--output');a=parser.parse_args()
 if a.action=='train':train()
 elif a.action=='validate':validate()
 else:
  p=predict(a.field,np.loadtxt(a.starts),np.loadtxt(a.weights) if a.weights else None);p.to_csv(a.output,index=False) if a.output else print(p.to_string(index=False))
