import json, numpy as np
from scipy.stats import qmc
from pathlib import Path
P=Path(__file__).resolve().parents[1]; D=P/'data'; g0=.020672421866402616
spec=[(2,7,1.55,1.0,1.4),(2,8,2.2,.9,1.7),(2,11,1.8,1.3,1.2),(3,6,2.3,.8,1.5),(3,8,1.7,1.3,1.9),(4,10,1.8,.85,1.7),(5,11,1.35,1.2,1.3),(6,9,2.15,.85,1.4),(7,11,1.5,.9,1.8),(6,0,1.6,0,1.5),(4,4,1.7,1.,1.4),(2,2,3.8,1.,1.2)]
rows=[]
for i,(p,n,s,b,e) in enumerate(spec):
 g=s*g0; phase=float((i*.713+.31)%(2*np.pi)); terms=[[p,0,g,0,0]]
 if n==p: terms=[[p,0,g/np.sqrt(2),0,-g/np.sqrt(2)]]
 elif n:terms.append([n,0,0,0,-g*b])
 rows.append(dict(id=200+i,label=f'{p},{n}; s={s}',g=g,eta=e,phase=phase,terms=terms,category='new_radial'))
(D/'new_protocol.json').write_text(json.dumps({'rows':rows,'horizon':5000,'chi':.244,'seed':180600},indent=2))
with open(D/'new_jobs.txt','w') as f:
 for r in rows:f.write(' '.join(map(str,[r['id'],r['g'],r['eta'],r['phase'],len(r['terms']),*[x for t in r['terms'] for x in t]]))+'\n')
s=np.vstack([qmc.Sobol(4,scramble=True,seed=180600+i*7919).random_base2(4) for i in range(8)]);z=.9375*np.sqrt(s[:,0])*np.exp(2j*np.pi*s[:,1]);u=np.sqrt(s[:,2])*np.exp(2j*np.pi*s[:,3]);np.savetxt(D/'new_starts.txt',np.c_[z.real,z.imag,u.real,u.imag],fmt='%.17g')
