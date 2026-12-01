import os
os.environ['OPENBLAS_NUM_THREADS']='1'
from fields import fit
import pandas as pd,numpy as np
cases=pd.read_csv('cases.csv'); co=np.load('coeff.npy');radii=np.load('radii.npy');fields=np.load('fields.npy');fval=pd.read_csv('field_validation.csv'); rows=[]; new=[]; frows=[];fnew=[];scale=100000*1.6605390666e-27*.008**2*(2*np.pi*1e5)**2/1.602176634e-19
for a in [.3,.4,.5]:
 c,e,f=fit(a);cc,e2,f2=fit(a,64);fnew.append(cc);frows.append([a,e,e2,f,f2,np.max(abs(c-cc)),cc[0,4].real,cc[0,8].real,abs(cc[0,8]/cc[0,4])]);p=cc[0,4:45:4].real;q=cc[1,4:45:4].imag; ur=250*.5413395699434834/p[0]
 for scheme in ['R','S']:
  u=ur*(1 if scheme=='R' else np.sqrt(2)); k=u/scale; rows.append([len(cases)+len(rows),f'ext_g{a:.1f}',scheme,u,k,1]);new.append([k,*p,*(q if scheme=='R' else q*0)])
print(frows);pd.concat([cases,pd.DataFrame(rows,columns=cases.columns)]).to_csv('cases.csv',index=False);co=np.concatenate([co,new]);co.tofile('cases.bin');np.save('coeff.npy',co);np.save('fields.npy',np.concatenate([fields,fnew]));np.save('radii.npy',np.r_[radii,[.3,.4,.5]]);pd.concat([fval,pd.DataFrame(frows,columns=fval.columns)]).to_csv('field_validation.csv',index=False)
