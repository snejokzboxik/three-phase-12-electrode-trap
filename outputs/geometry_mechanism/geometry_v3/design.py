import numpy as np,pandas as pd
from pathlib import Path
base=Path('../geometry_mechanism_v2'); co=np.load(base/'coeff.npy');scale=250/co[32,0]; p=co[32,1:12];c=co[32,12:23];d=np.zeros(11);d[:4]=[.6759840978648081,.00979482702576701,-.0001704191194963501,-.0000483310287756715];rows=[]; arr=[]
def add(panel,s,U,E,lam=np.nan,field=None,src='h50_symmetry'):
 if field is None: a,b=(p,c) if s=='R' else (p,c*0) if s=='S' else (d,d*0)
 else:a,b=field
 rows.append([len(rows),panel,s,U,E,lam,U/scale,src]);arr.append([U/scale,*a,*b,np.sqrt(E/5),int(s=='D')])
lam=np.geomspace(.25,4,20);lam[np.argmin(abs(lam-1))]=1
for E in [.5,1,2.5,5]:
 for l in lam:
  for s in 'RSD':add('map',s,250*l*(np.sqrt(2) if s=='S' else 1),E,l)
for U in np.linspace(0,250,21):
 for s in 'RSD':add('hardware',s,U,5)
pd.DataFrame(rows,columns='case panel scheme U Emax_eV lambda kappa field'.split()).to_csv('design.csv',index=False);np.array(arr).tofile('cases.bin');np.save('coeff.npy',np.array(arr));print(len(rows))
