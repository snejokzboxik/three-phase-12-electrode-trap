from pathlib import Path
import numpy as np
from scipy.stats import qmc
D=Path(__file__).resolve().parents[1]/'data'
for name,seed,count in [('train',15152026,4096),('test',15162026,2048)]:
 s=np.vstack([qmc.Sobol(4,scramble=True,seed=seed+i*104729).random_base2(int(np.log2(count//8))) for i in range(8)])
 z=.9375*np.sqrt(s[:,0])*np.exp(2j*np.pi*s[:,1]);u=np.sqrt(s[:,2])*np.exp(2j*np.pi*s[:,3]);np.savetxt(D/f'starts_{name}.txt',np.c_[z.real,z.imag,u.real,u.imag],fmt='%.17g')
np.savetxt(D/'snapshot_times.txt',list(range(33))+[64,65,128,129,256,257,512,513,1000],fmt='%d')
