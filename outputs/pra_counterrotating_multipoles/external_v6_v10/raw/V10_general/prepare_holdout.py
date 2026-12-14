import numpy as np
from scipy.stats import qmc
from pathlib import Path
P=Path(__file__).parent
s=np.vstack([qmc.Sobol(4,scramble=True,seed=9108763+i*7919).random_base2(6) for i in range(8)]);z=.9375*np.sqrt(s[:,0])*np.exp(2j*np.pi*s[:,1]);u=np.sqrt(s[:,2])*np.exp(2j*np.pi*s[:,3]);np.savetxt(P/'starts_holdout.txt',np.c_[z.real,z.imag,u.real,u.imag],fmt='%.17g')
ids=[0,3,13,39,63,64,67,78,82,89,96,100,103,104,105]
with open(P/'jobs_dop.txt','w') as f:
 for line in open(P/'jobs.txt'):
  if int(line.split()[0]) in ids:f.write(line)
