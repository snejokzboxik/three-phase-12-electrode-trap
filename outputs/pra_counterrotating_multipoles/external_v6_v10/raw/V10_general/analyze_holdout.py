import json, pathlib, numpy as np,pandas as pd
from scipy.optimize import brentq
from scipy.ndimage import map_coordinates
from skimage.morphology import reconstruction
from scipy.stats import t
P=pathlib.Path(__file__).parent; cfg=json.loads((P/'protocol.json').read_text());starts=np.loadtxt(P/'starts_holdout.txt');z=starts[:,0]+1j*starts[:,1];u=starts[:,2]+1j*starts[:,3];rho=abs(z);chi0=cfg['chi'];rows=cfg['rows']
def terms(r):
 return [(k,complex(a,b),complex(c,d)) for k,a,b,c,d in r['terms']]
def vals(r,z):
 f=np.zeros_like(z,dtype=complex);h=f.copy();df=f.copy();dh=f.copy()
 for k,a,b in terms(r):
  f+=a*z**(k-1);h+=b*z**(k-1);df+=(k-1)*a*z**(k-2);dh+=(k-1)*b*z**(k-2)
 return (abs(f)**2+abs(h)**2)/r['g']**2,abs(f)+abs(h),abs(df)+abs(dh)
def radial(r):return sum(abs(a)>1e-14 for k,a,b in terms(r))<=1 and sum(abs(b)>1e-14 for k,a,b in terms(r))<=1
def pred(r,N):
 W,mu,chi=vals(r,z);vel2=r['eta']*abs(u)**2;H=W+vel2; L2=r['eta']*np.imag(z.conj()*u)**2; out=[];bounds=[]
 if radial(r):
  f=lambda x:vals(r,np.array(x+0j));am=brentq(lambda x:x+f(x)[1]-1,0,1); ac=1 if f(1)[2]<=chi0 else (0 if f(0)[2]>chi0 else brentq(lambda x:f(x)[2]-chi0,0,1));
  for a in [1,am,min(am,ac)]:
   out.append((rho<a)&(H<f(a)[0]+L2/a**2) if a>0 else np.zeros(len(z),bool));bounds.append(a)
 else:
  x=np.linspace(-1.01,1.01,N);Z=x[None,:]+1j*x[:,None];R=abs(Z);WG,MG,CG=vals(r,Z);ix=(z.real-x[0])/(x[1]-x[0]);iy=(z.imag-x[0])/(x[1]-x[0]);inds=np.array([iy,ix]);
  for kind in range(3):
   inside=(R<1);ins=(rho<1)
   if kind>=1:inside&=(R+MG<1);ins&=(rho+mu<1)
   if kind>=2:inside&=(CG<=chi0);ins&=(chi<=chi0)
   # Discrete minimax to outside. Retain W at exterior nearest-neighbor cells,
   # set exterior seeds to their W; thus cost includes boundary grid sample.
   mask=WG.copy();seed=np.where(inside,mask.max()+1,mask);B=reconstruction(seed,mask,method='erosion',footprint=np.ones((3,3)))
   bb=map_coordinates(B,inds,order=1,mode='nearest');out.append(ins&(H<bb));bounds.append(inside.sum()*(x[1]-x[0])**2/np.pi)
 return np.array(out),bounds
records=[];individual=[]
for r in rows:
 i=r['id'];a=pd.read_csv(P/f'holdout128/{i}.csv');b=pd.read_csv(P/f'holdout128/{i}.csv');assert len(a)==len(b)==len(z) and np.array_equal(a.id,b.id);y=(b.status==1).to_numpy();assert not (a.status==3).any() and not (b.status==3).any();pr,bounds=pred(r,401);pr2,_=pred(r,201);d=dict(id=i,label=r['label'],category=r['category'],radial=radial(r),rf64=100*(a.status==1).mean(),rf128=100*y.mean(),status_diff=100*np.mean((a.status==1).to_numpy()!=y),grid_delta_pp=100*np.max(abs(pr.mean(axis=1)-pr2.mean(axis=1))),rf_ci_half_pp=100*t.ppf(.975,7)*y.reshape(8,64).mean(1).std(ddof=1)/np.sqrt(8));
 for j,k in enumerate(['M0','Mmu','Mfull']):
  d[k]=100*pr[j].mean();d[k+'_err']=d[k]-d['rf128'];d[k+'_acc']=100*np.mean(pr[j]==y);d[k+'_false_protected']=100*np.mean(pr[j]&~y);d[k+'_false_unprotected']=100*np.mean(~pr[j]&y);d[k+'_domain']=bounds[j]
 for k in range(len(z)):individual.append([i,k,int(y[k]),*[int(x[k]) for x in pr]])
 records.append(d)
f=pd.DataFrame(records);f.drop(columns=['rf64','status_diff']).to_csv(P/'holdout_summary.csv',index=False);pd.DataFrame(individual,columns=['case','id','RF','M0','Mmu','Mfull']).to_csv(P/'holdout_predictions.csv',index=False)
for name,df in [('all',f),*f.groupby('category')]:
 print(name,len(df),'MAE',df[['M0_err','Mmu_err','Mfull_err']].abs().mean().round(3).to_dict(),'bias',df.Mfull_err.mean(),'acc',df.Mfull_acc.mean(),'max',df.Mfull_err.abs().max(),'grid',df.grid_delta_pp.max())
print(f.sort_values('Mfull_err').head(8)[['label','rf128','M0','Mmu','Mfull','grid_delta_pp']].to_string(index=False));print(f.sort_values('Mfull_err').tail(8)[['label','rf128','M0','Mmu','Mfull','grid_delta_pp']].to_string(index=False))
