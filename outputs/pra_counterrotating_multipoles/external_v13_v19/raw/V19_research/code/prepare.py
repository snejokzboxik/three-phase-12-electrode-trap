import json,numpy as np
from scipy.stats import qmc
from pathlib import Path
P=Path(__file__).resolve().parents[1]; D=P/'data'; g0=.0206724218664
rng=np.random.default_rng(190619)
rows=[]
for i,(orders,s,eta) in enumerate([([2,4,7],1.6,1.3),([2,5,8,11],2.2,1.6),([3,5,9],1.5,1.3),([4,8,12],2,1.4),([5,7,10],2.2,1.7),([6,9,13],1.6,1.2),([2,3,6,9],2.6,1.7),([4,5,8,11],2.4,1.5)]):
 g=s*g0; terms=[]
 for k in orders:
  a,b=g*rng.uniform(.25,1.15,2)*np.exp(1j*rng.uniform(0,2*np.pi,2)); terms.append([k,a.real,a.imag,b.real,b.imag])
 rows.append(dict(id=300+i,label=f'mixed {orders}',category='new_mixed',g=g,eta=eta,phase=float(rng.uniform(0,2*np.pi)),terms=terms))
(D/'new_protocol.json').write_text(json.dumps({'rows':rows,'horizon':5000,'seed':190619,'frozen':{'theta':.27,'lam':.5}},indent=2))
with open(D/'new_jobs.txt','w') as f:
 for r in rows:f.write(' '.join(map(str,[r['id'],r['g'],r['eta'],r['phase'],len(r['terms']),*[x for t in r['terms'] for x in t]]))+'\n')
s=np.vstack([qmc.Sobol(4,scramble=True,seed=190619+i*7919).random_base2(3) for i in range(8)]);z=.9375*np.sqrt(s[:,0])*np.exp(2j*np.pi*s[:,1]);u=np.sqrt(s[:,2])*np.exp(2j*np.pi*s[:,3]);np.savetxt(D/'new_starts.txt',np.c_[z.real,z.imag,u.real,u.imag],fmt='%.17g')
