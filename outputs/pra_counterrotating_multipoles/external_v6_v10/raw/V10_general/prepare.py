import numpy as np,json,pathlib
from scipy.stats import qmc
P=pathlib.Path(__file__).parent; G=4*.541339569943*.009546882869;rng=np.random.default_rng(12061210)
old={(2,3),(2,4),(3,6),(4,8),(4,12),(6,12),(3,4),(5,8),(5,10),(2,5),(4,6),(6,9),(3,8),(4,10),(6,11)}
pairs=[(p,n) for p in range(2,9) for n in range(p+1,15) if (p,n) not in old];pairs=[pairs[i] for i in np.linspace(0,len(pairs)-1,32,dtype=int)];rows=[]
def add(label,cat,g,eta,terms,phase=0):
 rows.append(dict(id=len(rows),label=label,category=cat,g=g,eta=eta,phase=phase,terms=[[k,complex(a).real,complex(a).imag,complex(b).real,complex(b).imag] for k,a,b in terms]))
for p,n in pairs:
 for s,b,e in [(.65,.65,.8),(2,1.15,1.6)]:
  g=G*s;add(f'{p},{n}; s={s}','new_pair',g,e,[(p,1j*g,0),(n,0,-1j*g*b)])
for p in [2,3,4,6]:
 for s in [.75,2]:
  g=G*s
  for kind in ['rotating','standing']:add(f'{kind} {p}; s={s}','classic',g,1.2,[(p,1j*g if kind=='rotating' else g/np.sqrt(2),0 if kind=='rotating' else -g/np.sqrt(2))])
for j in range(20):
 p=int(rng.integers(2,7));n=int(rng.integers(3,6));ks=[p]+sorted(rng.choice(np.arange(p+1,15),n-1,replace=False).tolist());g=G*[.65,1,2][j%3];terms=[(p,1j*g,0)]
 for k in ks[1:]:
  a=g*rng.uniform(.15,.9)*np.exp(1j*rng.uniform(0,2*np.pi));terms.append((k,a,0) if rng.random()<.5 else (k,0,a))
 add(f'random {j+1}: {ks}','random_spectrum',g,[.55,1.25,2][j%3],terms,float(rng.uniform(0,2*np.pi)))
# Symmetry-projected FEM h50 coefficients from V3 rf_scan.cpp
rs=[.5413395699434834,.17834938162715697,0,.001179327977600786,.005580520114895508,0,-.0003949022546076951,.0001691292350814999,0,-.000038827556171052964,-8.724684060872068e-7];rc=[.5413395699434994,-.17834938162710576,0,.0011793279772291942,-.005580520112995042,0,-.0003949022539326808,-.0001691292338805335,0,-.000038827552551479357,8.724625591962151e-7]
for s in [.65,1,2]:
 kap=.009546882869*s;g=4*rs[0]*kap
 for kind in ['R','S']:
  pp=np.array(rs)*kap*(1 if kind=='R' else np.sqrt(2));cc=np.array(rc)*kap if kind=='R' else np.zeros(len(rs));terms=[]
  for i,(a,b) in enumerate(zip(pp,cc)):
   k=4*(i+1)
   if a or b:terms.append((k,1j*k*(a+b)/2,1j*k*(b-a)/2))
  add(f'FEM {kind}; s={s}','FEM_h50_sym',g,1.2,terms)
(P/'protocol.json').write_text(json.dumps(dict(gref=G,chi=.244,rho_i=.9375,N=256,scrambles=8,horizon=1000,pairs=pairs,seed=12061210,rows=rows),indent=2))
with open(P/'jobs.txt','w') as f:
 for r in rows:print(r['id'],r['g'],r['eta'],r['phase'],len(r['terms']),*[x for t in r['terms'] for x in t],file=f)
a=np.vstack([qmc.Sobol(4,scramble=True,seed=812091+i*7919).random_base2(5) for i in range(8)]);z=.9375*np.sqrt(a[:,0])*np.exp(2j*np.pi*a[:,1]);u=np.sqrt(a[:,2])*np.exp(2j*np.pi*a[:,3]);np.savetxt(P/'starts.txt',np.c_[z.real,z.imag,u.real,u.imag],fmt='%.17g');print(len(rows),pairs)
