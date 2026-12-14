from pathlib import Path
import numpy as np
from scipy.stats import qmc
D=Path(__file__).resolve().parents[1]/'data'
for j,name in enumerate(['cold','outer_hot','hard_ring']):
 s=np.vstack([qmc.Sobol(4,scramble=True,seed=15172026+j*1000003+i*104729).random_base2(7) for i in range(8)])
 R,E=s[:,0],s[:,2]
 if name=='cold': E=-np.log1p(-E*(1-np.exp(-3)))/3
 if name=='outer_hot': R=np.log1p(R*np.expm1(3))/3; E=np.log1p(E*np.expm1(3))/3
 if name=='hard_ring': R=.65+.35*R;E=.65+.35*E
 z=.9375*np.sqrt(R)*np.exp(2j*np.pi*s[:,1]);u=np.sqrt(E)*np.exp(2j*np.pi*s[:,3]);np.savetxt(D/f'starts_direct_{name}.txt',np.c_[z.real,z.imag,u.real,u.imag],fmt='%.17g'); (D/f'direct_{name}').mkdir(exist_ok=True)
