import json, numpy as np
from pathlib import Path
from scipy.stats import qmc
P=Path(__file__).resolve().parents[1]; D=P/'data'; V=P.parent/'V10_general'; G=json.loads((V/'protocol.json').read_text())['gref']; rng=np.random.default_rng(116122026)
rows=[]
for src,name,offset in [(V,'history',0),(V/'mixed_external','mixed',106)]:
 cfg=json.loads((src/'protocol.json').read_text()); print(src, len(cfg['rows']))
 for r in cfg['rows']:
  old=r['id']; r=dict(r); r.update(id=offset+old,source=name,old_id=old);rows.append(r)
new=[]
def add(label,cat,g,eta,terms,phase):
 r=dict(id=130+len(new),label=label,category=cat,g=g,eta=eta,phase=phase,terms=[[k,complex(a).real,complex(a).imag,complex(b).real,complex(b).imag] for k,a,b in terms],source='new');new.append(r)
for p,n in [(2,8),(2,15),(3,11),(4,15),(5,13),(7,13),(8,15),(3,5)]:
 for s,b,e in [(.85,.8,.7),(2.6,1.05,1.7)]:
  g=G*s;add(f'pair {p},{n}; s={s}','new_pair',g,e,[(p,1j*g,0),(n,0,-1j*g*b)],float(rng.uniform(0,2*np.pi)))
for i in range(16):
 p=int(rng.integers(2,7));ks=[p]+sorted(rng.choice(np.arange(p+1,17),3,replace=False).tolist());g=G*[.7,1.4,2.4,3.2][i%4];e=[.4,1.3,2.1,1.7][i%4];terms=[(p,1j*g,0)]
 for k in ks[1:]:
  a=g*rng.uniform(.15,.7)*np.exp(1j*rng.uniform(0,2*np.pi));b=g*rng.uniform(.15,.7)*np.exp(1j*rng.uniform(0,2*np.pi));terms.append((k,a,b))
 add(f'mixed {i}: {ks}','new_mixed',g,e,terms,float(rng.uniform(0,2*np.pi)))
for s in [.15,.23,.26,.38]:
 for h in [0.,1.]:
  g=s/(1+h);add(f'quadrupole chi={s}; h/f={h}','new_quad',g,1.0,[(2,1j*g,1j*g*h)],0.)
rows+=new
(D/'protocol.json').write_text(json.dumps(dict(gref=G,chi=.244,rho_i=.9375,horizon=1000,rows=rows,seed=116122026),indent=2))
def jobfile(name,rr):
 with open(D/name,'w') as f:
  for r in rr:print(r['id'],r['g'],r['eta'],r['phase'],len(r['terms']),*[x for t in r['terms'] for x in t],file=f)
jobfile('jobs_history.txt',rows[:106]);jobfile('jobs_mixed.txt',rows[106:130]);jobfile('jobs_new.txt',new);jobfile('jobs_controls.txt',[r for r in new if (r['id']-130)%4==1 or r['category']=='new_quad']);jobfile('jobs_old_focus.txt',[rows[i] for i in [1,3,7,9,13,39,63,100,101,102,103,104,105]])
for src,dst in [(V/'starts_holdout.txt','starts_history.txt'),(V/'mixed_external/starts.txt','starts_mixed.txt')]: (D/dst).write_bytes(src.read_bytes())
s=np.vstack([qmc.Sobol(4,scramble=True,seed=11612299+i*104729).random_base2(6) for i in range(8)]);z=.9375*np.sqrt(s[:,0])*np.exp(2j*np.pi*s[:,1]);u=np.sqrt(s[:,2])*np.exp(2j*np.pi*s[:,3]);np.savetxt(D/'starts_new.txt',np.c_[z.real,z.imag,u.real,u.imag],fmt='%.17g')
print('total',len(rows),'new',len(new))
