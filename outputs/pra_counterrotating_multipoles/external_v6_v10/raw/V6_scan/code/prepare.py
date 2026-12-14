import numpy as np
from scipy.stats import qmc
from pathlib import Path
root=Path(__file__).resolve().parents[1]; d=root/'data'; d.mkdir(exist_ok=True)
pairs=[(2,3),(2,4),(3,6),(4,8),(4,12),(6,12)]
u=np.concatenate([qmc.Sobol(4,scramble=True,seed=20261206+104729*k).random_base2(7) for k in range(4)])
r=.9375*np.sqrt(u[:,0]); a=2*np.pi*u[:,1]; v=np.sqrt(u[:,2]); b=2*np.pi*u[:,3]
np.savetxt(d/'starts.txt',np.c_[r*np.cos(a),r*np.sin(a),v*np.cos(b),v*np.sin(b)],fmt='%.17g')
jobs=[(p,n,s,b) for p,n in pairs for s in range(3) for b in range(16) if b or (p,n) not in [(2,4),(4,12)]]
np.savetxt(d/'jobs.txt',jobs,fmt='%d')
controls=[(p,n,s,b) for p,n in pairs for s,b in [(0,7),(1,0),(1,7),(2,10),(2,15)] if b or (p,n) not in [(2,4),(4,12)]]
np.savetxt(d/'controls.txt',controls,fmt='%d')
