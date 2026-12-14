import json,numpy as np
from pathlib import Path
P=Path(__file__).resolve().parents[1]; D=P/'data'; g0=.0206724218664;rng=np.random.default_rng(190620)
rows=[]
for i,(orders,s,eta) in enumerate([([2,4,7],1.3,.7),([2,5,8,11],1.8,.9),([3,5,9],1.2,.7),([4,8,12],1.6,.8),([5,7,10],1.6,.8),([6,9,13],1.4,.7),([2,3,6,9],1.8,.9),([4,5,8,11],1.8,.7)]):
 g=s*g0;terms=[]
 for j,k in enumerate(orders):
  a,b=g*(np.array([1.,.25]) if j==0 else rng.uniform(.12,.45,2))*np.exp(1j*rng.uniform(0,2*np.pi,2)); terms.append([k,a.real,a.imag,b.real,b.imag])
 rows.append(dict(id=310+i,label=f'leading dominated {orders}',category='new_leading',g=g,eta=eta,phase=float(rng.uniform(0,2*np.pi)),terms=terms))
(D/'leading_protocol.json').write_text(json.dumps({'rows':rows,'horizon':5000,'seed':190620,'frozen':{'theta':.27,'lam':.5}},indent=2))
with open(D/'leading_jobs.txt','w') as f:
 for r in rows:f.write(' '.join(map(str,[r['id'],r['g'],r['eta'],r['phase'],len(r['terms']),*[x for t in r['terms'] for x in t]]))+'\n')
