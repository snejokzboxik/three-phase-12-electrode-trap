import numpy as np,pandas as pd
from scipy.stats import qmc
from pathlib import Path
b=Path('../geometry_mechanism_v2');co=np.load(b/'coeff.npy');scale=250/co[32,0]; rows=[]; a=[]
# Four fresh independent scrambles, same physical measure; non-overlapping seeds.
seeds=[121112+104729*k for k in range(8,12)]; pts=np.vstack([qmc.Sobol(d=4,scramble=True,seed=s).random_base2(8) for s in seeds]);r=.9375*np.sqrt(pts[:,0]);theta=2*np.pi*pts[:,1];v=np.sqrt(10/scale*pts[:,2]);phi=2*np.pi*pts[:,3];starts=np.c_[r*np.cos(theta),r*np.sin(theta),v*np.cos(phi),v*np.sin(phi)];assert len(starts)==1024
# Original archive velocity energy conversion checked separately.
for i in [297,298,299,300,301,302]:rows.append([len(rows),i]);a.append(np.load('coeff.npy')[i])
Path('holdout').mkdir(exist_ok=True);np.array(a).tofile('holdout/cases.bin');starts.tofile('holdout/starts.bin');pd.DataFrame(starts,columns=pd.read_csv('starts.csv').columns).to_csv('holdout/starts.csv',index=False);pd.DataFrame(rows,columns=['case','original_case']).to_csv('holdout/design.csv',index=False);print(seeds,scale,np.max(np.linalg.norm(starts[:,2:],axis=1)))
