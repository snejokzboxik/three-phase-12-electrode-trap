import numpy as np,json,pathlib
from scipy.stats import qmc
P=pathlib.Path(__file__).parent;G=4*.541339569943*.009546882869;rng=np.random.default_rng(1260326);rows=[]
for j in range(24):
 p=int(rng.integers(2,7));n=int(rng.integers(3,6));ks=[p]+sorted(rng.choice(np.arange(p+1,15),n-1,replace=False).tolist());g=G*[.65,1,2][j%3];eta=[.4,1.1,1.8,2.4][j%4];terms=[]
 for i,k in enumerate(ks):
  amp=g*(1 if i==0 else rng.uniform(.15,1.0));angle=rng.uniform(.15,np.pi/2-.15);a=amp*np.cos(angle)*np.exp(1j*rng.uniform(0,2*np.pi));b=amp*np.sin(angle)*np.exp(1j*rng.uniform(0,2*np.pi));terms.append([k,a.real,a.imag,b.real,b.imag])
 rows.append(dict(id=106+j,label=f'mixed {j+1}: {ks}',category='both_helicities',g=g,eta=eta,phase=float(rng.uniform(0,2*np.pi)),terms=terms))
(P/'protocol.json').write_text(json.dumps(dict(gref=G,chi=.244,rho_i=.9375,N=512,scrambles=8,horizon=1000,seed=1260326,rows=rows),indent=2))
with open(P/'jobs.txt','w') as f:
 for r in rows:print(r['id'],r['g'],r['eta'],r['phase'],len(r['terms']),*[x for t in r['terms'] for x in t],file=f)
a=np.vstack([qmc.Sobol(4,scramble=True,seed=1631202+i*7919).random_base2(6) for i in range(8)]);z=.9375*np.sqrt(a[:,0])*np.exp(2j*np.pi*a[:,1]);u=np.sqrt(a[:,2])*np.exp(2j*np.pi*a[:,3]);np.savetxt(P/'starts.txt',np.c_[z.real,z.imag,u.real,u.imag],fmt='%.17g')
