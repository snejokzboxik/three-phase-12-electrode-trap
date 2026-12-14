from pathlib import Path
from scipy.stats import qmc,t
import numpy as np,pandas as pd,json,sys
from model import G,measure,aperture,RHO,classify
D=Path(__file__).resolve().parents[1]/'data'/'boundary';D.mkdir(exist_ok=True)
regimes=[(3,4,2,.25,13),(4,12,2,1.,10),(4,8,1,1.,12)]
if sys.argv[1]=='prepare':
 for i,(p,n,s,eta,b) in enumerate(regimes):
  u=np.concatenate([qmc.Sobol(4,scramble=True,seed=31081206+104729*j).random_base2(6) for j in range(8)]);r=RHO*np.sqrt(u[:,0]);ang=2*np.pi*u[:,1];v=np.sqrt(eta*u[:,2]);th=2*np.pi*u[:,3];np.savetxt(D/f'starts_{i}.txt',np.c_[r*np.cos(ang),r*np.sin(ang),v*np.cos(th),v*np.sin(th)],fmt='%.17g');np.savetxt(D/f'jobs_{i}.txt',[(p,n,s,0),(p,n,s,b)],fmt='%d')
  for folder in ['standard','extended','standard64','extended64']:(D/f'{i}/{folder}').mkdir(exist_ok=True,parents=True)
else:
 out=[];compare=[]
 for i,(p,n,s,eta,b) in enumerate(regimes):
  g=G*[.5,1,2][s];aext=1+g*(1+b/10);vs={}
  for bb in [0,b]:
   for folder in ['standard','extended','standard64','extended64']:
    x=pd.read_csv(D/f'{i}/{folder}/{p}_{n}_{s}_{bb}.csv');assert len(x)==512 and x.status.isin([0,1,2]).all();vs[bb,folder]=x.status.to_numpy()==1
   x,y=vs[bb,'standard'],vs[bb,'extended'];delta=y.astype(int)-x.astype(int);assert not (x&~y).any();out.append(dict(p=p,n=n,eta=eta,scale=[.5,1,2][s],b=bb,extended_radius=aext,standard_pct=100*x.mean(),extended_pct=100*y.mean(),recovered=int(delta.sum()),lost_standard=int((~x).sum()),still_lost=int((~y).sum()),standard_step_diff_pp=100*(x.astype(int)-vs[bb,'standard64']).mean(),extended_step_diff_pp=100*(y.astype(int)-vs[bb,'extended64']).mean()))
  for folder in ['standard','extended']:
   delta=vs[b,folder].astype(int)-vs[0,folder].astype(int);v=100*delta.reshape(8,64).mean(axis=1);m=v.mean();h=t.ppf(.975,7)*v.std(ddof=1)/np.sqrt(8);compare.append(dict(p=p,n=n,eta=eta,scale=[.5,1,2][s],b=b,folder=folder,gain_pp=m,lo=m-h,hi=m+h))
 pd.DataFrame(out).to_csv(D/'boundary.csv',index=False);pd.DataFrame(compare).to_csv(D/'paired_effects.csv',index=False);print(pd.DataFrame(out).to_string(index=False));print(pd.DataFrame(compare).to_string(index=False))
